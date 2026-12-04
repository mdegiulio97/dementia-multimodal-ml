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


def test_rehearsal_scores_forward_transfer_on_a_stand_in(setup, monkeypatch):
    from dementia_ml.eeg import transfer

    true = setup["external"].groupby("person").label.first()
    forward = []
    real = transfer.transfer

    def spy(train_df, external_df, *a, **k):
        if not train_df.person.isin(true.index).any():  # trained on CAUEEG
            forward.append(external_df.groupby("person").label.first())
        return real(train_df, external_df, *a, **k)

    monkeypatch.setattr(transfer, "transfer", spy)
    res = json.loads(final.run(CFG, part="validation", **setup).read_text())
    assert forward and all(not f.equals(true) for f in forward)
    assert all(sorted(f) == sorted(true) for f in forward)  # same class counts
    assert "stand-in" in res["rehearsal_external"]


def test_test_run_refuses_before_fitting_when_a_set_was_opened(setup, monkeypatch):
    setup["log"].write_text("ds004504_external\t2026-01-01\tx\n")

    def boom(*a, **k):
        raise AssertionError("fitted although the run cannot open its sets")

    monkeypatch.setattr(leakage, "fit_for", boom)
    with pytest.raises(RuntimeError, match="already opened"):
        final.run(CFG, part="test", **setup)
    assert setup["log"].read_text().splitlines() == ["ds004504_external\t2026-01-01\tx"]


def test_preflight_missing_external_age_stops_before_the_lock(setup):
    setup["external"].loc[setup["external"].index[:3], "age"] = float("nan")
    with pytest.raises(ValueError, match="age"):
        final.run(CFG, part="test", **setup)
    assert not setup["log"].exists()


def test_preflight_feature_columns_must_match(setup):
    ext = setup["external"]
    setup["external"] = ext.drop(columns=[c for c in ext.columns if c not in leakage.META][0])
    with pytest.raises(ValueError, match="feature columns"):
        final.run(CFG, part="test", **setup)
    assert not setup["log"].exists()


def test_phase_b_error_is_recorded_and_the_run_goes_on(setup, monkeypatch):
    def boom(*a, **k):
        raise ValueError("boom")

    monkeypatch.setattr(leakage, "official_split", boom)
    res = json.loads(final.run(CFG, part="test", **setup).read_text())
    assert res["official_split"]["Dementia_vs_Normal/logreg"] == {"error": "ValueError: boom"}
    assert len(setup["log"].read_text().splitlines()) == 2
    assert res["transfer_forward"] and '"error"' not in json.dumps(res["transfer_forward"])


def test_no_model_is_fitted_after_the_lock_opens(tmp_path, make_caueeg, monkeypatch):
    from dementia_ml.eeg import transfer

    root = make_caueeg(tmp_path / "data", n_per_class=10, n_test=3)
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
    log = tmp_path / "lock.log"

    def guard(mod, name):
        real = getattr(mod, name)

        def wrapped(*a, **k):
            if log.exists():
                raise AssertionError(f"{name} fitted after the lock was opened")
            return real(*a, **k)

        monkeypatch.setattr(mod, name, wrapped)

    for mod, name in ((leakage, "_fit"), (leakage, "fit_for"), (leakage, "select_candidates"),
                      (leakage, "_cv_safe"), (transfer, "home_probs")):  # fmt: skip
        guard(mod, name)
    cfg = {**CFG, "tasks": ["Dementia_vs_Normal", "3class"]}
    path = final.run(cfg, root=root, cache=tmp_path / "cache", out_root=tmp_path, log=log,
                     part="test", external=ext, repo=repo)  # fmt: skip
    text = path.read_text()
    assert '"error"' not in text
    res = json.loads(text)
    assert res["official_split"]["3class/logreg"]["all"]["auc"]["estimate"] is not None
    assert res["official_split"]["Dementia_vs_Normal/logreg"]["no_overlap"]["auc"] is not None
    assert not re.search(r'"\d{5}"', text)


def test_to_cpu_moves_every_fitted_network():
    moved = []

    class Net:
        def to_cpu(self):
            moved.append(self)
            return self

    fits = {"a": Net(), "b": object(), "c": [1, 2]}
    final._to_cpu(fits)
    assert moved == [fits["a"]]
