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
