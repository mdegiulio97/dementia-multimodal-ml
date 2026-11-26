import json
import re
import subprocess

import pytest

from dementia_ml.eeg import cohorts, final, leakage

CFG = {
    "tasks": ["Dementia_vs_Normal"],
    "models": {"logreg": {"name": "logreg", "search": True}, "knn": {"name": "knn"}},
    "official_models": ["logreg", "knn"],
    "age_models": ["logreg"],
    "transfer_models": ["knn"],
    "transfer_task": "Dementia_vs_Normal",
    "n_boot": 20,
    "seed": 0,
    "max_epochs": 10,
}


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def setup(tmp_path, make_caueeg):
    root = make_caueeg(tmp_path / "data", n_per_class=8)
    ext_root = make_caueeg(tmp_path / "ext", n_per_class=8, seed=1)
    ext = cohorts.feature_table("caueeg", tmp_path / "cache_ext", root=ext_root, max_epochs=10)
    ext = ext[ext.label != "MCI"].copy()
    for col in ("recording", "person"):
        ext[col] = "x" + ext[col]
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty",
         "-m", "x")  # fmt: skip
    _git(repo, "tag", "eeg-leakage-plan-v2")
    kw = dict(root=root, cache=tmp_path / "cache", out_root=tmp_path, log=tmp_path / "lock.log",
              external=ext, repo=repo)  # fmt: skip
    return kw


def test_final_rehearsal_writes_no_lock(setup):
    path = final.run(CFG, part="validation", **setup)
    res = json.loads(path.read_text())
    assert path.name == "final_rehearsal_aggregate.json" and res["part"] == "validation"
    assert {"official_split", "h1_age_only_contrast", "age_increment", "select_on_test",
            "transfer_forward", "transfer_reverse"} <= res.keys()  # fmt: skip
    assert not setup["log"].exists()


def test_final_failing_fit_leaves_lock_untouched(setup, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("fit failed")

    monkeypatch.setattr(leakage, "fit_for", boom)
    with pytest.raises(RuntimeError, match="fit failed"):
        final.run(CFG, part="test", **setup)
    assert not setup["log"].exists()


def test_final_opens_each_set_once(setup):
    path = final.run(CFG, part="test", **setup)
    lines = setup["log"].read_text().splitlines()
    assert [ln.split("\t")[0] for ln in lines] == ["caueeg_test", "ds004504_external"]
    assert path.name == "final_aggregate.json"
    with pytest.raises(RuntimeError, match="already opened"):
        final.run(CFG, part="test", **setup)


def test_final_output_has_no_serials(setup):
    path = final.run(CFG, part="validation", **setup)
    assert not re.search(r'"\d{5}"', path.read_text())  # serials are always JSON strings
