# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Architecture gates enforcing megaRL's acyclic 3-Mega-repo isolation invariants."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "megarl"
FORBIDDEN_CORE_IMPORTS = frozenset(
    {
        "megarl_recipes",
        "mega_recipes",
        "megainfer_recipes",
        "torch",
    }
)


def _iter_imports(py_file: Path) -> list[tuple[int, str]]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                hits.append((node.lineno, alias.name.split(".")[0]))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            hits.append((node.lineno, node.module.split(".")[0]))
    return hits


def test_core_megarl_never_imports_recipes_or_external_frameworks() -> None:
    violations: list[str] = []
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        for lineno, top in _iter_imports(py_file):
            if top in FORBIDDEN_CORE_IMPORTS:
                rel = py_file.relative_to(REPO_ROOT)
                violations.append(f"{rel}:{lineno}: forbidden import {top!r}")
    assert not violations, "Core src/megarl/ architecture violations:\n" + "\n".join(violations)


def test_cold_import_megarl_stays_isolated() -> None:
    env = dict(os.environ)
    ws_root = REPO_ROOT.parent
    py_paths = [
        str(ws_root / "tensorplay-main"),
        str(REPO_ROOT / "src"),
    ]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, megarl\n"
                "forbidden = ('megarl_recipes', 'mega_recipes', 'megainfer_recipes', 'torch')\n"
                "bad = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]\n"
                "assert not bad, f'unexpected modules on import megarl: {bad}'\n"
                "print('MEGARL_COLD_ISOLATION_OK')\n"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "MEGARL_COLD_ISOLATION_OK" in proc.stdout


def test_pyproject_has_no_external_framework_or_legacy_recipe_deps() -> None:
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"torch' not in text and "'torch" not in text
    assert "mega-recipe" not in text
    assert "megarl-recipes" in text
