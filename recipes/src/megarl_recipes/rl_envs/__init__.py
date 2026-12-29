# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Domain-specific RL environment harnesses decoupled from ``megaRL`` core."""

from .cua_env import (
    BehaviorBestOfNSelector,
    BehaviorNarrative,
    CUAHarnessEnvBackend,
    CUATrajectoryReward,
    CUATrajectoryRewardConfig,
    ComparativeJudge,
    DesktopRPCEnvBackend,
    grounding_iou_reward,
    grounding_point_in_box_reward,
)
from .embodied_env import (
    HILCorrectionBuffer,
    HILTransition,
    JobSafetyValidator,
    RUAHarnessEnvBackend,
    SimRPCEnvBackend,
    WorldModelEnvBackend,
)
from .locomotion import (
    AuxLossFn,
    LocomotionPPOConfig,
    LocomotionPPOTrainer,
    OnPolicyRolloutStorage,
    RolloutMiniBatch,
    SharedMemoryVecEnvClient,
    SharedMemoryVecEnvLayout,
    SharedMemoryVecEnvServer,
    StudentTeacherDistiller,
    SymmetryFn,
    VectorizedControlEnv,
)

__all__ = [
    "AuxLossFn",
    "BehaviorBestOfNSelector",
    "BehaviorNarrative",
    "CUAHarnessEnvBackend",
    "CUATrajectoryReward",
    "CUATrajectoryRewardConfig",
    "ComparativeJudge",
    "DesktopRPCEnvBackend",
    "HILCorrectionBuffer",
    "HILTransition",
    "JobSafetyValidator",
    "LocomotionPPOConfig",
    "LocomotionPPOTrainer",
    "OnPolicyRolloutStorage",
    "RUAHarnessEnvBackend",
    "RolloutMiniBatch",
    "SharedMemoryVecEnvClient",
    "SharedMemoryVecEnvLayout",
    "SharedMemoryVecEnvServer",
    "SimRPCEnvBackend",
    "StudentTeacherDistiller",
    "SymmetryFn",
    "VectorizedControlEnv",
    "WorldModelEnvBackend",
    "grounding_iou_reward",
    "grounding_point_in_box_reward",
]
