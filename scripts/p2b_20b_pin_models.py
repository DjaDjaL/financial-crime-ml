"""Project 2C, step 20b: pin the model artefacts the API can load, and show that a tampered file is refused.

Run from the repository root (no API call):
    uv run --extra aml --extra agent python scripts/p2b_20b_pin_models.py
Reads/writes: data/models/<folder>/artifact_manifest.json for every model folder under data/models/
Writes:       reports/p2b_20b_pin_models_medium.txt

1. For each folder under data/models/ (the MLflow pyfunc folder the API loads by default, the plain scorer folder):
   write the manifest (SHA-256 of every file) - do it right after (re)exporting a model, then commit/ship it with
   the model; verify it immediately.
2. Tamper test on a COPY in a temporary folder: change one byte of the largest file, then add a file; both must be
   refused by serving/integrity.verify, and a copy without manifest must be refused too (fail-closed).
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fincrime.common.config import repo_path
from fincrime.common.report import TextReport
from fincrime.serving.integrity import MANIFEST, IntegrityError, file_hashes, verify, write_manifest


def expect_refused(folder: Path, what: str, rep: TextReport) -> None:
    try:
        verify(folder, allow_unpinned=False)
        rep.log(f"  {what}: ACCEPTED (this is a failure of the control)")
    except IntegrityError as e:
        rep.log(f"  {what}: refused - {str(e)[:160]}")


def main() -> None:
    rep = TextReport("p2b_20b_pin_models_medium")
    models = repo_path("data/models")
    folders = [p for p in sorted(models.iterdir()) if p.is_dir()] if models.exists() else []
    rep.section("1. Pin every model folder")
    if not folders:
        rep.log("no folder under data/models: nothing to pin")
    for f in folders:
        hashes = file_hashes(f)
        write_manifest(f)
        verify(f)
        size = sum(p.stat().st_size for p in f.rglob("*") if p.is_file())
        rep.log(f"{f.name}: {len(hashes)} files ({size / 1e6:.1f} MB) pinned in {MANIFEST}, verified")
    rep.section("2. Tamper tests on a copy")
    for f in folders:
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / f.name
            shutil.copytree(f, copy)
            verify(copy)
            files = [p for p in copy.rglob("*") if p.is_file() and p.name != MANIFEST]
            target = max(files, key=lambda p: p.stat().st_size)
            data = bytearray(target.read_bytes())
            data[len(data) // 2] ^= 0x01  # flip one bit in the middle of the file
            target.write_bytes(bytes(data))
            rep.log(f"{f.name}:")
            expect_refused(copy, f"one bit changed in {target.relative_to(copy).as_posix()}", rep)
            shutil.copytree(f, copy, dirs_exist_ok=True)  # restore
            (copy / "extra.pkl").write_bytes(b"not a model")
            expect_refused(copy, "a file added", rep)
            (copy / "extra.pkl").unlink()
            (copy / MANIFEST).unlink()
            expect_refused(copy, "no manifest", rep)
    rep.save()


if __name__ == "__main__":
    main()
