"""Next-generation token-first session trees and KV × MicroVM Co-Forking.

Traditional agentic RL loops re-render message histories every turn (causing
re-tokenization drift) and run independent linear rollouts (repeating repo
setup and prefill across every GRPO branch).

This module provides two composable primitives that eliminate both bottlenecks:

* :class:`TokenSessionTree` — a stateful, append-only token tree keyed by
  ``node_id``. Rollout generations append exact sampled ``token_ids``,
  ``logprobs``, ``policy_versions``, ``sampling_logprobs``, ``top_logprobs``,
  and ``routed_experts`` without ever re-tokenizing assistant turns.
  :meth:`TokenSessionTree.linearize` emits Rust-validated
  :class:`~megarl.contracts.AgentTrajectory` leaves with exact tree-level
  once-only masking (each shared assistant node trains at most once across
  sibling branches).
* :class:`CoForkCoordinator` — pairs a :class:`TokenSessionTree` node (KV /
  radix prefix anchor via sticky ``session_id``) with a
  :class:`~megarl.env.ForkableEnvBackend` snapshot (e.g. ``kvcache-ai/AgentENV``
  / E2B Firecracker microVM). One checkpoint forks ``n`` parallel branches
  sharing both the KV prefix and the CoW microVM state, with guaranteed
  teardown and async disaggregated execution.
"""

from __future__ import annotations

import asyncio
import dataclasses
import enum
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from . import contracts
from .contracts import (
    AgentMediaAttachment,
    AgentToolCall,
    AgentTrajectory,
    RolloutRequest,
    SamplingParams,
    TrajectoryRecord,
)
from .env import EnvBackend, ForkableEnvBackend, MediaObservation, truncate_observation
from .rollout import RolloutError, RolloutService
from .tools import ParsedToolCall, ToolError


class Finish(str, enum.Enum):
    STOP = "stop"
    MAX_TURNS = "max_turns"
    MAX_TOKENS = "max_tokens"
    TOOL_ERROR = "tool_error"
    TIMEOUT = "timeout"


_FINISH_CODES = {
    Finish.STOP: 0,
    Finish.MAX_TURNS: 1,
    Finish.MAX_TOKENS: 2,
    Finish.TOOL_ERROR: 3,
    Finish.TIMEOUT: 4,
}


@dataclasses.dataclass(slots=True)
class TokenNode:
    """One immutable span of tokens inside a :class:`TokenSessionTree`."""

    node_id: int
    parent_id: int | None
    role: int  # 0 = prompt, 1 = assistant, 2 = observation
    turn_id: int
    token_ids: tuple[int, ...]
    logprobs: tuple[float, ...] = ()
    policy_versions: tuple[int, ...] = ()
    sampling_logprobs: tuple[float, ...] = ()
    top_logprobs: tuple[tuple[tuple[int, float], ...], ...] = ()
    routed_experts: tuple[tuple[int, ...], ...] = ()
    tool_calls: tuple[AgentToolCall, ...] = ()
    media_attachments: tuple[AgentMediaAttachment, ...] = ()
    reward: float | None = None
    finish_reason: int = 0
    trainable: bool = False
    loss_mask_override: tuple[int, ...] | None = None
    children: list[int] = dataclasses.field(default_factory=list)


class TokenSessionTree:
    """Thread-safe, token-first trajectory tree with native once-only masking."""

    def __init__(
        self,
        prompt_token_ids: Sequence[int],
        *,
        request_id: int = 0,
        session_id: int | None = None,
        policy_version: int = 0,
        initial_media: Sequence[MediaObservation] = (),
    ) -> None:
        prompt_list = [int(t) for t in prompt_token_ids]
        root_media: list[AgentMediaAttachment] = []
        for item in initial_media:
            vis_ids = tuple(int(t) for t in item.token_ids)
            if not vis_ids:
                continue
            if item.evicted:
                root_media.append(
                    AgentMediaAttachment(
                        turn=0,
                        insert_at=0,
                        num_tokens=len(vis_ids),
                        grid_hw=(int(item.grid_hw[0]), int(item.grid_hw[1])),
                        content_hash=str(item.content_hash),
                        media_handle=item.media_handle,
                        evicted=True,
                    )
                )
            else:
                start = len(prompt_list)
                prompt_list.extend(vis_ids)
                root_media.append(
                    AgentMediaAttachment(
                        turn=0,
                        insert_at=start,
                        num_tokens=len(vis_ids),
                        grid_hw=(int(item.grid_hw[0]), int(item.grid_hw[1])),
                        content_hash=str(item.content_hash),
                        media_handle=item.media_handle,
                        evicted=False,
                    )
                )
        prompt = tuple(prompt_list)
        if not prompt:
            raise ValueError("TokenSessionTree requires a non-empty prompt")
        self.request_id = int(request_id)
        self.session_id = int(session_id if session_id is not None else request_id)
        self.policy_version = int(policy_version)
        self._lock = threading.RLock()
        self._next_id = 1
        root = TokenNode(
            node_id=0,
            parent_id=None,
            role=0,
            turn_id=0,
            token_ids=prompt,
            media_attachments=tuple(root_media),
            trainable=False,
        )
        self._nodes: dict[int, TokenNode] = {0: root}

    @property
    def root_id(self) -> int:
        return 0

    def node(self, node_id: int) -> TokenNode:
        with self._lock:
            if node_id not in self._nodes:
                raise KeyError(f"unknown node_id: {node_id}")
            return self._nodes[node_id]

    def _path(self, node_id: int) -> list[TokenNode]:
        chain: list[TokenNode] = []
        cur: int | None = node_id
        while cur is not None:
            node = self._nodes[cur]
            chain.append(node)
            cur = node.parent_id
        chain.reverse()
        return chain

    def context_tokens(self, node_id: int) -> list[int]:
        """Exact token prefix from root to ``node_id`` (no re-tokenization)."""
        with self._lock:
            tokens: list[int] = []
            for node in self._path(node_id):
                tokens.extend(node.token_ids)
            return tokens

    def leaf_ids(self) -> list[int]:
        """All leaf node ids (excluding the root when any child exists)."""
        with self._lock:
            leaves = [
                nid for nid, node in self._nodes.items() if not node.children and nid != 0
            ]
            return leaves if leaves else [0]

    def _next_turn_id(self, parent: TokenNode, *, role: int) -> int:
        if role == 1:
            # First assistant after root stays turn 0; after an observation,
            # the observation already bumped turn_id.
            return parent.turn_id
        if role == 2:
            return parent.turn_id + 1
        return parent.turn_id

    def append_prompt(
        self, parent_id: int, token_ids: Sequence[int], *, turn_id: int | None = None
    ) -> TokenNode:
        """Append non-trainable conditioning tokens under ``parent_id``."""
        ids = tuple(int(t) for t in token_ids)
        with self._lock:
            parent = self._nodes[parent_id]
            nid = self._next_id
            self._next_id += 1
            node = TokenNode(
                node_id=nid,
                parent_id=parent_id,
                role=0,
                turn_id=(
                    int(turn_id)
                    if turn_id is not None
                    else self._next_turn_id(parent, role=0)
                ),
                token_ids=ids,
                logprobs=(0.0,) * len(ids),
                policy_versions=(0,) * len(ids),
                trainable=False,
            )
            parent.children.append(nid)
            self._nodes[nid] = node
            return node

    def realign(
        self, node_id: int, rendered: Sequence[int], common_prefix: int
    ) -> int:
        """Replace tokens from ``common_prefix`` onward and mask drifted assistant spans.

        Returns the number of replaced tokens.
        """
        with self._lock:
            path = self._path(node_id)
            total = sum(len(n.token_ids) for n in path)
            offset = 0
            for node in path:
                length = len(node.token_ids)
                end = offset + length
                if end > common_prefix:
                    node.token_ids = tuple(int(t) for t in rendered[offset:end])
                    if node.role == 1 and node.trainable:
                        base = (
                            list(node.loss_mask_override)
                            if node.loss_mask_override is not None
                            else [1] * length
                        )
                        for j in range(max(0, common_prefix - offset), length):
                            base[j] = 0
                        node.loss_mask_override = tuple(base)
                offset = end
            return max(0, total - common_prefix)

    def append_assistant(
        self,
        parent_id: int,
        record: TrajectoryRecord,
        *,
        trainable: bool = True,
        tool_calls: Sequence[AgentToolCall] = (),
        reward: float | None = None,
    ) -> TokenNode:
        """Attach an exact rollout generation as an assistant child node."""
        output = tuple(int(t) for t in record.token_ids)
        if not output:
            raise RolloutError("assistant generation produced zero tokens")
        if len(record.logprobs) != len(output):
            raise RolloutError(
                f"logprobs/tokens misaligned ({len(record.logprobs)} vs {len(output)})"
            )
        if len(record.policy_versions) != len(output):
            raise RolloutError("policy_versions/tokens misaligned")
        if record.sampling_logprobs and len(record.sampling_logprobs) != len(output):
            raise RolloutError("sampling_logprobs/tokens misaligned")
        if record.top_logprobs and len(record.top_logprobs) != len(output):
            raise RolloutError("top_logprobs/tokens misaligned")
        if record.routed_experts and len(record.routed_experts) != len(output):
            raise RolloutError("routed_experts/tokens misaligned")

        with self._lock:
            parent = self._nodes[parent_id]
            nid = self._next_id
            self._next_id += 1
            turn_id = self._next_turn_id(parent, role=1)
            normalized_calls = tuple(
                dataclasses.replace(call, turn=turn_id) for call in tool_calls
            )
            node = TokenNode(
                node_id=nid,
                parent_id=parent_id,
                role=1,
                turn_id=turn_id,
                token_ids=output,
                logprobs=tuple(float(v) for v in record.logprobs),
                policy_versions=tuple(int(v) for v in record.policy_versions),
                sampling_logprobs=tuple(float(v) for v in record.sampling_logprobs),
                top_logprobs=tuple(
                    tuple((int(t), float(p)) for t, p in row)
                    for row in record.top_logprobs
                ),
                routed_experts=tuple(
                    tuple(int(e) for e in row) for row in record.routed_experts
                ),
                tool_calls=normalized_calls,
                reward=float(reward) if reward is not None else None,
                finish_reason=int(record.finish_reason),
                trainable=trainable,
            )
            parent.children.append(nid)
            self._nodes[nid] = node
            return node

    def append_observation(
        self,
        parent_id: int,
        token_ids: Sequence[int],
        *,
        reward: float | None = None,
        tool_calls: Sequence[AgentToolCall] = (),
        media: Sequence[MediaObservation] = (),
        finish_reason: int = 0,
    ) -> TokenNode:
        """Append non-trainable environment/tool/visual observation tokens."""
        with self._lock:
            parent = self._nodes[parent_id]
            nid = self._next_id
            self._next_id += 1
            turn_id = self._next_turn_id(parent, role=2)
            combined: list[int] = []
            node_media: list[AgentMediaAttachment] = []
            for item in media:
                vis_ids = tuple(int(t) for t in item.token_ids)
                if not vis_ids:
                    continue
                if item.evicted:
                    node_media.append(
                        AgentMediaAttachment(
                            turn=turn_id,
                            insert_at=0,
                            num_tokens=len(vis_ids),
                            grid_hw=(int(item.grid_hw[0]), int(item.grid_hw[1])),
                            content_hash=str(item.content_hash),
                            media_handle=item.media_handle,
                            evicted=True,
                        )
                    )
                else:
                    local_start = len(combined)
                    combined.extend(vis_ids)
                    node_media.append(
                        AgentMediaAttachment(
                            turn=turn_id,
                            insert_at=local_start,
                            num_tokens=len(vis_ids),
                            grid_hw=(int(item.grid_hw[0]), int(item.grid_hw[1])),
                            content_hash=str(item.content_hash),
                            media_handle=item.media_handle,
                            evicted=False,
                        )
                    )
            combined.extend(int(t) for t in token_ids)
            ids = tuple(combined)
            node = TokenNode(
                node_id=nid,
                parent_id=parent_id,
                role=2,
                turn_id=turn_id,
                token_ids=ids,
                logprobs=(0.0,) * len(ids),
                policy_versions=(0,) * len(ids),
                tool_calls=tuple(tool_calls),
                media_attachments=tuple(node_media),
                reward=float(reward) if reward is not None else None,
                finish_reason=int(finish_reason),
                trainable=False,
            )
            parent.children.append(nid)
            self._nodes[nid] = node
            return node

    def generate(
        self,
        parent_id: int,
        rollout: RolloutService,
        *,
        max_new_tokens: int = 128,
        sampling: SamplingParams | None = None,
        policy_version: int | None = None,
        model: str | None = None,
        session_affinity: bool = True,
    ) -> TokenNode:
        """Sample one assistant turn from ``rollout`` at ``parent_id``."""
        prompt = self.context_tokens(parent_id)
        request = RolloutRequest(
            request_id=self.request_id,
            policy_version=int(
                policy_version if policy_version is not None else self.policy_version
            ),
            prompt_token_ids=prompt,
            max_new_tokens=int(max_new_tokens),
            n=1,
            sampling=sampling or SamplingParams(1.0, 1.0, 0, None, True, 0),
            session_id=self.session_id if session_affinity else None,
            model=model,
        )
        generated = list(rollout.generate(request))
        if len(generated) != 1:
            raise RolloutError(f"expected 1 trajectory, got {len(generated)}")
        return self.append_assistant(parent_id, generated[0])

    def linearize(
        self,
        leaf_ids: Sequence[int] | None = None,
        *,
        once_only: bool = True,
        terminal_rewards: Mapping[int, float] | None = None,
        finish_reasons: Mapping[int, int] | None = None,
        validate: bool = True,
    ) -> list[AgentTrajectory]:
        """Linearize leaves into Rust-validated :class:`AgentTrajectory` rows.

        When ``once_only=True``, every assistant :class:`TokenNode` is trained
        at most once across sibling leaves (the first leaf visiting it keeps
        ``loss_mask=1``; later siblings emit it with ``loss_mask=0``).
        """
        with self._lock:
            targets = list(leaf_ids) if leaf_ids is not None else self.leaf_ids()
            trained_nodes: set[int] = set()
            trajectories: list[AgentTrajectory] = []

            for leaf_id in targets:
                path = self._path(leaf_id)
                root = path[0]
                prompt_ids = list(root.token_ids)
                prompt_len = len(prompt_ids)
                token_ids = list(prompt_ids)
                roles = [0] * prompt_len
                turns = [0] * prompt_len
                mask = [0] * prompt_len

                response_nodes = path[1:]
                has_sampling = any(bool(n.sampling_logprobs) for n in response_nodes)
                has_top = any(bool(n.top_logprobs) for n in response_nodes)
                has_routed = any(bool(n.routed_experts) for n in response_nodes)

                logps: list[float] = []
                versions: list[int] = []
                sampling: list[float] = []
                tops: list[list[tuple[int, float]]] = []
                routed: list[list[int]] = []
                calls: list[AgentToolCall] = []
                step_rewards: list[float] = []
                media_attachments: list[AgentMediaAttachment] = list(root.media_attachments)

                parent_branch_id: int | None = None
                for ancestor in path[:-1]:
                    if len(ancestor.children) > 1:
                        parent_branch_id = ancestor.node_id

                for node in response_nodes:
                    node_offset = len(token_ids)
                    length = len(node.token_ids)
                    token_ids.extend(node.token_ids)
                    for att in node.media_attachments:
                        if att.evicted:
                            media_attachments.append(att)
                        else:
                            media_attachments.append(
                                dataclasses.replace(att, insert_at=node_offset + att.insert_at)
                            )
                    roles.extend([node.role] * length)
                    turns.extend([node.turn_id] * length)
                    if node.role == 1 and node.trainable:
                        if once_only and node.node_id in trained_nodes:
                            mask.extend([0] * length)
                        else:
                            if once_only:
                                trained_nodes.add(node.node_id)
                            if node.loss_mask_override is not None:
                                mask.extend(node.loss_mask_override)
                            else:
                                mask.extend([1] * length)
                    else:
                        mask.extend([0] * length)

                    if node.logprobs:
                        logps.extend(node.logprobs)
                    else:
                        logps.extend([0.0] * length)
                    if node.policy_versions:
                        versions.extend(node.policy_versions)
                    else:
                        versions.extend([0] * length)
                    if has_sampling:
                        sampling.extend(
                            node.sampling_logprobs
                            if node.sampling_logprobs
                            else [0.0] * length
                        )
                    if has_top:
                        tops.extend(
                            [list(row) for row in node.top_logprobs]
                            if node.top_logprobs
                            else [[] for _ in range(length)]
                        )
                    if has_routed:
                        routed.extend(
                            [list(row) for row in node.routed_experts]
                            if node.routed_experts
                            else [[] for _ in range(length)]
                        )
                    calls.extend(node.tool_calls)
                    if node.reward is not None:
                        step_rewards.append(node.reward)

                terminal: float | None = None
                if terminal_rewards is not None and leaf_id in terminal_rewards:
                    terminal = float(terminal_rewards[leaf_id])
                elif step_rewards:
                    terminal = float(sum(step_rewards))

                finish_code = (
                    int(finish_reasons[leaf_id])
                    if finish_reasons is not None and leaf_id in finish_reasons
                    else int(path[-1].finish_reason)
                )

                traj = AgentTrajectory(
                    request_id=self.request_id,
                    policy_version=self.policy_version,
                    prompt_len=prompt_len,
                    token_ids=token_ids,
                    logprobs=logps,
                    top_logprobs=tops if has_top else [],
                    policy_versions=versions,
                    token_roles=roles,
                    turn_ids=turns,
                    loss_mask=mask,
                    reward=terminal,
                    finish_reason=finish_code,
                    payload_handle=None,
                    sampling_logprobs=sampling if has_sampling else [],
                    routed_experts=routed if has_routed else [],
                    tool_calls=calls,
                    step_rewards=step_rewards,
                    branch_id=leaf_id,
                    parent_branch_id=parent_branch_id,
                    media_attachments=media_attachments,
                )
                if validate:
                    contracts.validate(traj)
                trajectories.append(traj)
            return trajectories


# ---------------------------------------------------------------------------
# Co-Fork: KV Prefix × MicroVM joint branching
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class CoForkCheckpoint:
    """Joint checkpoint binding a token-tree node to an env/microVM snapshot."""

    tree: TokenSessionTree
    node_id: int
    snapshot_id: str
    session_id: int
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


class CoForkBranch:
    """One active branch pairing a live cursor in ``TokenSessionTree`` with a forked env."""

    def __init__(
        self,
        tree: TokenSessionTree,
        node_id: int,
        env: EnvBackend,
        *,
        branch_index: int = 0,
    ) -> None:
        self.tree = tree
        self.node_id = node_id
        self.env = env
        self.branch_index = branch_index
        self.finish: Finish = Finish.STOP
        self.generate_secs = 0.0
        self.env_secs = 0.0
        self._closed = False

    def step_model(
        self,
        rollout: RolloutService,
        *,
        max_new_tokens: int = 128,
        sampling: SamplingParams | None = None,
        policy_version: int | None = None,
        model: str | None = None,
    ) -> TokenNode:
        t0 = time.monotonic()
        node = self.tree.generate(
            self.node_id,
            rollout,
            max_new_tokens=max_new_tokens,
            sampling=sampling,
            policy_version=policy_version,
            model=model,
        )
        self.generate_secs += time.monotonic() - t0
        self.node_id = node.node_id
        return node

    def step_env(
        self,
        action_text: str,
        tokenizer: Any,
        *,
        parsed_calls: Sequence[ParsedToolCall] = (),
        turn: int = 0,
        max_obs_chars: int = 4096,
        truncate_side: str = "right",
    ) -> tuple[bool, bool, str]:
        """Step the forked env and append the observation as a child TokenNode.

        Returns ``(done, truncated, error)``.
        """
        t0 = time.monotonic()
        step_res = self.env.step(action_text, parsed_calls=parsed_calls, turn=turn)
        self.env_secs += time.monotonic() - t0

        calls_log = [
            AgentToolCall(
                id=call.id,
                name=call.name,
                arguments_json=call.arguments_json,
                turn=turn,
                ok=bool(res.ok),
                elapsed_ms=int(res.elapsed_ms),
            )
            for call, res in zip(parsed_calls, step_res.tool_results)
        ]
        obs_text = truncate_observation(
            step_res.observation, max_obs_chars, side=truncate_side
        )
        obs_ids = tokenizer.encode(obs_text) if obs_text else []
        if obs_ids or step_res.media or step_res.reward is not None or calls_log:
            node = self.tree.append_observation(
                self.node_id,
                obs_ids,
                reward=step_res.reward,
                tool_calls=calls_log,
                media=step_res.media,
            )
            self.node_id = node.node_id
        return bool(step_res.done), bool(step_res.truncated), step_res.error

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.env.close()

    def __enter__(self) -> CoForkBranch:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class CoForkCoordinator:
    """Orchestrates joint KV-prefix + microVM snapshot/fork rollouts.

    Works synchronously (via a reusable thread pool) or asynchronously (via
    :meth:`run_branches_async` with bounded concurrency so slow microVM steps
    never stall the async control plane).
    """

    def __init__(self, *, max_workers: int = 4) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        self.max_workers = max_workers
        self._pool: ThreadPoolExecutor | None = None
        self._lock = threading.Lock()

    def _executor(self) -> ThreadPoolExecutor | None:
        if self.max_workers <= 1:
            return None
        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=self.max_workers, thread_name_prefix="megarl-cofork"
                )
            return self._pool

    def checkpoint(
        self,
        tree: TokenSessionTree,
        node_id: int,
        env: ForkableEnvBackend,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> CoForkCheckpoint:
        """Snapshot the environment at ``node_id`` for subsequent parallel forks."""
        snap_id = env.snapshot()
        return CoForkCheckpoint(
            tree=tree,
            node_id=node_id,
            snapshot_id=snap_id,
            session_id=tree.session_id,
            metadata=dict(metadata or {}),
        )

    def fork(
        self,
        checkpoint: CoForkCheckpoint,
        seed_env: ForkableEnvBackend,
        n: int,
    ) -> list[CoForkBranch]:
        """Fork ``n`` independent microVMs pinned to ``checkpoint.node_id``."""
        if n < 1:
            raise ValueError("n must be >= 1")
        branches: list[CoForkBranch] = []
        try:
            for idx in range(n):
                child_env = seed_env.fork(checkpoint.snapshot_id)
                branches.append(
                    CoForkBranch(
                        checkpoint.tree,
                        checkpoint.node_id,
                        child_env,
                        branch_index=idx,
                    )
                )
        except Exception:
            for branch in branches:
                branch.close()
            raise
        return branches

    def _run_one_branch(
        self,
        branch: CoForkBranch,
        rollout: RolloutService,
        tokenizer: Any,
        *,
        max_turns: int,
        max_new_tokens_per_turn: int,
        tool_format: str,
        strict: bool,
        max_obs_chars: int,
        truncate_side: str,
        reward_fn: Callable[[CoForkBranch], float] | None,
    ) -> tuple[int, int, float | None]:
        try:
            for turn in range(max_turns):
                node = branch.step_model(
                    rollout, max_new_tokens=max_new_tokens_per_turn
                )
                text = tokenizer.decode(node.token_ids)
                try:
                    parsed = ParsedToolCall.parse(text, tool_format)
                except (ToolError, ValueError):
                    branch.finish = Finish.TOOL_ERROR
                    break
                parsed = [
                    dataclasses.replace(
                        call,
                        id=call.id
                        or f"{branch.tree.request_id}:{branch.branch_index}:{turn}:{i}",
                    )
                    for i, call in enumerate(parsed)
                ]
                done, truncated, error = branch.step_env(
                    text,
                    tokenizer,
                    parsed_calls=parsed,
                    turn=turn,
                    max_obs_chars=max_obs_chars,
                    truncate_side=truncate_side,
                )
                if error and strict:
                    branch.finish = Finish.TOOL_ERROR
                    break
                if truncated:
                    branch.finish = Finish.MAX_TURNS
                    break
                if done:
                    branch.finish = Finish.STOP
                    break
            else:
                branch.finish = Finish.MAX_TURNS

            terminal = float(reward_fn(branch)) if reward_fn is not None else None
            return branch.node_id, _FINISH_CODES[branch.finish], terminal
        finally:
            branch.close()

    def run_branches(
        self,
        checkpoint: CoForkCheckpoint,
        seed_env: ForkableEnvBackend,
        n: int,
        rollout: RolloutService,
        tokenizer: Any,
        *,
        max_turns: int = 8,
        max_new_tokens_per_turn: int = 128,
        tool_format: str = "auto",
        strict: bool = True,
        max_obs_chars: int = 4096,
        truncate_side: str = "right",
        once_only: bool = True,
        reward_fn: Callable[[CoForkBranch], float] | None = None,
        validate: bool = True,
    ) -> list[AgentTrajectory]:
        """Fork ``n`` branches from ``checkpoint``, execute in parallel, and linearize."""
        branches = self.fork(checkpoint, seed_env, n)
        pool = self._executor() if n > 1 else None
        kwargs = {
            "max_turns": max_turns,
            "max_new_tokens_per_turn": max_new_tokens_per_turn,
            "tool_format": tool_format,
            "strict": strict,
            "max_obs_chars": max_obs_chars,
            "truncate_side": truncate_side,
            "reward_fn": reward_fn,
        }
        try:
            if pool is None:
                results = [
                    self._run_one_branch(b, rollout, tokenizer, **kwargs)
                    for b in branches
                ]
            else:
                futures = [
                    pool.submit(self._run_one_branch, b, rollout, tokenizer, **kwargs)
                    for b in branches
                ]
                results = [f.result() for f in futures]
        finally:
            for branch in branches:
                branch.close()

        leaf_ids = [leaf for leaf, _, _ in results]
        finish_reasons = {leaf: code for leaf, code, _ in results}
        terminal_rewards = {
            leaf: rew for leaf, _, rew in results if rew is not None
        }
        return checkpoint.tree.linearize(
            leaf_ids,
            once_only=once_only,
            terminal_rewards=terminal_rewards or None,
            finish_reasons=finish_reasons,
            validate=validate,
        )

    async def run_branches_async(
        self,
        checkpoint: CoForkCheckpoint,
        seed_env: ForkableEnvBackend,
        n: int,
        rollout: RolloutService,
        tokenizer: Any,
        *,
        max_concurrency: int | None = None,
        max_turns: int = 8,
        max_new_tokens_per_turn: int = 128,
        tool_format: str = "auto",
        strict: bool = True,
        max_obs_chars: int = 4096,
        truncate_side: str = "right",
        once_only: bool = True,
        reward_fn: Callable[[CoForkBranch], float] | None = None,
        validate: bool = True,
    ) -> list[AgentTrajectory]:
        """Async disaggregated execution: slow microVM steps never block the event loop."""
        branches = await asyncio.to_thread(self.fork, checkpoint, seed_env, n)
        sem = asyncio.Semaphore(max(1, max_concurrency or self.max_workers))
        kwargs = {
            "max_turns": max_turns,
            "max_new_tokens_per_turn": max_new_tokens_per_turn,
            "tool_format": tool_format,
            "strict": strict,
            "max_obs_chars": max_obs_chars,
            "truncate_side": truncate_side,
            "reward_fn": reward_fn,
        }

        async def _run(branch: CoForkBranch) -> tuple[int, int, float | None]:
            async with sem:
                return await asyncio.to_thread(
                    self._run_one_branch, branch, rollout, tokenizer, **kwargs
                )

        try:
            results = await asyncio.gather(*(_run(b) for b in branches))
        finally:
            for branch in branches:
                branch.close()

        leaf_ids = [leaf for leaf, _, _ in results]
        finish_reasons = {leaf: code for leaf, code, _ in results}
        terminal_rewards = {
            leaf: rew for leaf, _, rew in results if rew is not None
        }
        return checkpoint.tree.linearize(
            leaf_ids,
            once_only=once_only,
            terminal_rewards=terminal_rewards or None,
            finish_reasons=finish_reasons,
            validate=validate,
        )

    def close(self) -> None:
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> CoForkCoordinator:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


__all__ = [
    "CoForkBranch",
    "CoForkCheckpoint",
    "CoForkCoordinator",
    "TokenNode",
    "TokenSessionTree",
]
