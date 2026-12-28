"""Project 2C, step 20: integrity of the model artefacts the API loads (pinned SHA-256 of every file).

Why. The dependency scan of step 19 found a LightGBM vulnerability (CVE-2026-92786): a crafted text model file can
make LightGBM write out of bounds while computing SHAP contributions - exactly what our scorer does (booster.txt,
predict(pred_contrib=True)). There is no fixed release yet. And the default model of the API is an MLflow pyfunc
folder, whose python_model is a cloudpickle file: loading a tampered one runs arbitrary code, no CVE needed. Both
risks require someone to REPLACE a model file. So the producer writes the hashes when it saves the model, and the
API refuses to load a folder whose files do not match (fail-closed: no manifest = refused, unless explicitly
allowed for a local experiment with MODEL_ALLOW_UNPINNED=1).
Basic: hashes next to the files (here). Medium: hashes kept apart from the files (in the image, in a registry) so
that an attacker who can write the folder cannot rewrite the manifest too. Advanced: signed models (OpenSSF model
signing with Sigstore), verified against the producer's identity.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

MANIFEST = "artifact_manifest.json"


class IntegrityError(RuntimeError):
    """The model folder does not match its pinned manifest (or has none)."""


def file_hashes(folder: str | Path) -> dict[str, str]:
    """SHA-256 of every file under `folder` except the manifest, keyed by POSIX relative path, sorted."""
    folder = Path(folder)
    out = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.name != MANIFEST and "__pycache__" not in p.parts:
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
            out[p.relative_to(folder).as_posix()] = h.hexdigest()
    return out


def write_manifest(folder: str | Path) -> Path:
    path = Path(folder) / MANIFEST
    path.write_text(json.dumps({"algorithm": "sha256", "files": file_hashes(folder)}, indent=1) + "\n",
                    encoding="utf-8")  # fmt: skip
    return path


def verify(folder: str | Path, allow_unpinned: bool | None = None) -> None:
    """Raise IntegrityError unless every file matches the manifest (no file changed, missing or added)."""
    folder = Path(folder)
    if allow_unpinned is None:
        allow_unpinned = os.environ.get("MODEL_ALLOW_UNPINNED") == "1"
    mpath = folder / MANIFEST
    if not mpath.exists():
        if allow_unpinned:
            return
        raise IntegrityError(f"no {MANIFEST} in {folder.name}: refusing to load an unpinned model "
                             f"(pin it with scripts/p2b_20b_pin_models.py, or set MODEL_ALLOW_UNPINNED=1 locally)")
    pinned = json.loads(mpath.read_text(encoding="utf-8"))["files"]
    now = file_hashes(folder)
    changed = sorted(k for k in pinned.keys() & now.keys() if pinned[k] != now[k])
    missing, added = sorted(pinned.keys() - now.keys()), sorted(now.keys() - pinned.keys())
    if changed or missing or added:
        raise IntegrityError(f"model folder {folder.name} does not match its manifest: changed {changed}, "
                             f"missing {missing}, added {added}")
