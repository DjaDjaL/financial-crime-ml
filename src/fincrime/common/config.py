"""Locate the repository and read the YAML configuration files.

Why this module exists
----------------------
Scripts are meant to be run from the repository root (`uv run python scripts/...`), but VS Code, pytest or a notebook
may start from another folder. Relative paths such as "data/raw/ieee" would then silently point to the wrong place.
We therefore resolve every path from the repository root, found from the location of this file:
    src/fincrime/common/config.py -> parents[0] = common, [1] = fincrime, [2] = src, [3] = repository root.

Limit: this assumes the package is used from the source tree (editable install, which is what `uv sync` does here).
It would break if the package were installed as a wheel elsewhere; not a concern for this project.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


def repo_path(relative: str | Path) -> Path:
    """Absolute path of a file or folder given relative to the repository root."""
    return REPO_ROOT / relative


def load_yaml(relative: str | Path) -> dict[str, Any]:
    """Read a YAML file (e.g. "configs/paths.yaml"). `safe_load` never executes code found in the file."""
    with open(repo_path(relative), encoding="utf-8") as f:
        return yaml.safe_load(f)
