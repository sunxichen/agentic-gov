"""Shared sys.path bootstrap for phase6 standalone scripts (plain python3)."""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_repo_import_paths(script_file: str | Path) -> Path:
    """Insert repo root and ``src/`` so ``phase6`` and ``agentic_gov`` resolve.

    Documented invocation is ``python3 scripts/<name>.py`` without requiring
    an activated venv editable install.
    """

    repo_root = Path(script_file).resolve().parents[1]
    src = repo_root / "src"
    for path in (repo_root, src):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    return repo_root
