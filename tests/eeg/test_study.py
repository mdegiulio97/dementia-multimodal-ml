import json
import subprocess
import sys
from pathlib import Path

from dementia_ml.eeg import study

ROOT = Path(__file__).resolve().parents[2]
SMALL = {
    "tasks": ["Dementia_vs_Normal"],
    "models": ["logreg"],
    "n_boot": 20,
    "seed": 0,
    "search": False,
    "fixed_sensitivity": False,
    "max_epochs": 10,
}


def test_development_writes_aggregate(tmp_path, make_caueeg):
    root = make_caueeg(tmp_path / "data", n_per_class=8)
    path = study.development(SMALL, root=root, cache=tmp_path / "cache", out_root=tmp_path)
    res = json.loads(path.read_text())
    assert path.name == "leakage_dev_aggregate.json"
    assert {
        "epoch_vs_recording",
        "selection_outside",
        "validation_split",
        "age_only_cv",
        "provenance",
    } <= res.keys()
    assert res["validation_split"]["Dementia_vs_Normal/logreg"]["note"] == "development data"
    guard = subprocess.run([sys.executable, str(ROOT / "scripts/check_no_adni.py"), str(path)])
    assert guard.returncode == 0
    assert '"00001"' not in path.read_text()


def test_development_never_opens_lockbox(tmp_path, make_caueeg, monkeypatch):
    from dementia_ml.eeg import lockbox

    def boom(*a, **k):
        raise AssertionError("lockbox opened in development")

    monkeypatch.setattr(lockbox, "open", boom)
    root = make_caueeg(tmp_path / "data", n_per_class=8)
    study.development(SMALL, root=root, cache=tmp_path / "cache", out_root=tmp_path)


def test_development_resume_skips_finished_comparisons(tmp_path, make_caueeg, monkeypatch):
    from dementia_ml.eeg import leakage

    root = make_caueeg(tmp_path / "data", n_per_class=8)
    kw = dict(root=root, cache=tmp_path / "cache", out_root=tmp_path)
    first = json.loads(study.development(SMALL, **kw).read_text())

    def boom(*a, **k):
        raise AssertionError("finished comparison recomputed")

    for name in ("epoch_vs_recording", "official_split", "selection_outside", "age_only"):
        monkeypatch.setattr(leakage, name, boom)
    res = json.loads(study.development(SMALL, resume=True, **kw).read_text())
    assert res["epoch_vs_recording"] == first["epoch_vs_recording"]
    assert res["provenance"]["created_utc"] == first["provenance"]["created_utc"]
    assert "resumed" in res["provenance"]


def test_development_resume_refuses_other_config(tmp_path, make_caueeg):
    import pytest

    root = make_caueeg(tmp_path / "data", n_per_class=8)
    kw = dict(root=root, cache=tmp_path / "cache", out_root=tmp_path)
    study.development(SMALL, **kw)
    with pytest.raises(ValueError, match="config"):
        study.development({**SMALL, "n_boot": 30}, resume=True, **kw)


V2 = {
    "tasks": ["Dementia_vs_Normal"],
    "models": {"lgbm_fixed": {"name": "lgbm", "search": False},
               "logreg_fixed": {"name": "logreg", "search": False},
               "knn": {"name": "knn"}},
    "epoch_models": ["knn"],
    "eegnet_tasks": ["3class"],
    "validation_models": ["lgbm_fixed", "knn"],
    "age_models": ["logreg_fixed"],
    "null_models": ["knn"],
    "null_task": "Dementia_vs_Normal",
    "n_perm": 2,
    "n_boot": 20,
    "seed": 0,
    "max_epochs": 10,
}  # fmt: skip


def test_development_v2_on_fixture(tmp_path, make_caueeg, monkeypatch):
    import re

    from dementia_ml.eeg import lockbox

    monkeypatch.setattr(lockbox, "open", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    root = make_caueeg(tmp_path / "data", n_per_class=8)
    path = study.development_v2(V2, root=root, cache=tmp_path / "cache", out_root=tmp_path)
    res = json.loads(path.read_text())
    assert path.name == "leakage_dev_v2_aggregate.json"
    assert {"epoch_vs_recording", "validation_split", "age_increment_validation", "epoch_null",
            "provenance"} <= res.keys()  # fmt: skip
    assert "Dementia_vs_Normal/knn" in res["epoch_vs_recording"]
    assert res["validation_split"]["Dementia_vs_Normal/lgbm_fixed"]["search"] is False
    assert res["epoch_null"]["knn"]["n_perm"] == 2
    assert not re.search(
        r"\b\d{5}\b", path.read_text().replace(res["provenance"]["git_commit"], "")
    )


def test_development_v2_resume(tmp_path, make_caueeg, monkeypatch):
    from dementia_ml.eeg import permutation

    root = make_caueeg(tmp_path / "data", n_per_class=8)
    kw = dict(root=root, cache=tmp_path / "cache", out_root=tmp_path)
    study.development_v2(V2, **kw)
    monkeypatch.setattr(permutation, "epoch_null", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("recomputed")))  # fmt: skip
    study.development_v2(V2, resume=True, **kw)


def test_make_model_specs():
    from dementia_ml.eeg import models

    assert models.make_model({"name": "lgbm", "search": False}) == ("lgbm", False)
    assert models.make_model({"name": "knn"}) == ("knn", False)
    assert models.make_model({"name": "logreg", "search": True}) == ("logreg", True)
