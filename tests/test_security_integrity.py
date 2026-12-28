"""Step 20: model artefact integrity and deterministic SQL (no API call)."""

import json

import pytest

from fincrime.agent.case_store import LEGACY_ORDER
from fincrime.serving.integrity import MANIFEST, IntegrityError, verify, write_manifest


def folder_with_model(tmp_path):
    (tmp_path / "booster.txt").write_text("tree\nsplit_feature=1\n")
    (tmp_path / "scorer_config.json").write_text(json.dumps({"a": 1}))
    write_manifest(tmp_path)
    return tmp_path


def test_pinned_folder_is_accepted(tmp_path):
    verify(folder_with_model(tmp_path), allow_unpinned=False)


@pytest.mark.parametrize("change", ["modify", "add", "remove", "no_manifest"])
def test_any_change_is_refused(tmp_path, change):
    f = folder_with_model(tmp_path)
    if change == "modify":
        (f / "booster.txt").write_text("tree\nsplit_feature=999999\n")
    elif change == "add":
        (f / "python_model.pkl").write_bytes(b"x")
    elif change == "remove":
        (f / "scorer_config.json").unlink()
    else:
        (f / MANIFEST).unlink()
    with pytest.raises(IntegrityError):
        verify(f, allow_unpinned=False)


def test_unpinned_allowed_only_explicitly(tmp_path, monkeypatch):
    (tmp_path / "booster.txt").write_text("x")
    monkeypatch.setenv("MODEL_ALLOW_UNPINNED", "1")
    verify(tmp_path)
    monkeypatch.delenv("MODEL_ALLOW_UNPINNED")
    with pytest.raises(IntegrityError):
        verify(tmp_path)


def test_every_new_order_clause_has_a_tie_break():
    for new, old in LEGACY_ORDER.items():
        assert len(new) > len(old) and new.replace(old.replace(" LIMIT", "").replace("LIMIT 3", ""), "")
