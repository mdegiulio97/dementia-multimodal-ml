import json

import numpy as np
import pandas as pd
import pytest

from dementia_ml.eeg import leakage, permutation


def _pair(n=30, n_ep=8, dims=10, fingerprint=1.0, seed=0):
    """Same people in a and b; labels unrelated to the features; optional person offset."""
    rng = np.random.default_rng(seed)
    labels = rng.permutation(["Dementia", "Normal"] * (n // 2))
    offsets = rng.normal(0, fingerprint, (n, dims))
    tables = []
    for cond in (0.0, 0.3):
        rows = []
        for p in range(n):
            for _ in range(n_ep):
                f = offsets[p] + cond + rng.normal(0, 0.3, dims)
                rows.append({"recording": f"r{cond}_{p:03d}", "person": f"{p:03d}",
                             "label": labels[p], "age": 65.0,
                             **{f"x{i}": v for i, v in enumerate(f)}})  # fmt: skip
        tables.append(pd.DataFrame(rows))
    return tables


def _units(df, unit):
    return df.groupby(unit).label.agg(["nunique", "first"])


def test_permute_units_keeps_counts_and_units():
    a, _ = _pair(n=20)
    out = permutation.permute_units(a, "recording", seed=1)
    u0, u1 = _units(a, "recording"), _units(out, "recording")
    assert (u1["nunique"] == 1).all()
    assert u0["first"].value_counts().to_dict() == u1["first"].value_counts().to_dict()
    assert (u0["first"] != u1["first"]).any()
    assert len(out) == len(a) and out.drop(columns="label").equals(a.drop(columns="label"))


def test_permute_pair_same_map():
    a, b = _pair()
    pa, pb = permutation.permute_pair(a, b, seed=3)
    la, lb = pa.groupby("person").label.first(), pb.groupby("person").label.first()
    assert la.equals(lb)
    assert not la.equals(a.groupby("person").label.first())


def test_permute_pair_label_mismatch_raises():
    a, b = _pair()
    b.loc[b.person == "000", "label"] = "FTD"
    with pytest.raises(ValueError, match="label"):
        permutation.permute_pair(a, b, seed=0)


def test_known_identity_null_detects_fingerprint():
    a, b = _pair(fingerprint=1.0)
    out = permutation.known_identity_null(a, b, "Dementia_vs_Normal", "lgbm", n_perm=10,
                                          search=False)  # fmt: skip
    assert out["share_d_positive"] >= 0.9 and out["d"]["median"] > 0.1
    assert {"median", "p2_5", "p97_5"} <= out["seen_auc"].keys()
    assert out["n_perm"] == 10 and out["model"] == "lgbm"
    assert "001" not in json.dumps(out)


def test_known_identity_null_no_fingerprint():
    a, b = _pair(fingerprint=0.0)
    out = permutation.known_identity_null(a, b, "Dementia_vs_Normal", "logreg", n_perm=10,
                                          search=False)  # fmt: skip
    assert abs(out["d"]["median"]) < 0.15


def test_epoch_null_recording_fingerprint():
    a, _ = _pair(n=30, fingerprint=1.0)
    out = permutation.epoch_null(a, "Dementia_vs_Normal", "knn", n_perm=5)
    assert out["epoch_auc"]["median"] > out["recording_auc"]["median"] + 0.1
    assert 0 <= out["share_inflation_positive"] <= 1 and "observed_inflation" in out


def test_known_identity_null_keeps_the_task_population(monkeypatch):
    from dementia_ml.eeg import repeat

    a, b = _pair(n=30)
    for t in (a, b):  # five people of a third class that the task leaves out
        t.loc[t.person.isin([f"{p:03d}" for p in range(5)]), "label"] = "FTD"
    seen = []
    real = repeat.seen_unseen

    def spy(x, y, task, *args, **kw):
        sub = x[x.label.isin(leakage.TASKS[task][0])]
        seen.append((frozenset(sub.person), sub.groupby("person").label.first().value_counts()
                     .to_dict()))  # fmt: skip
        return real(x, y, task, *args, **kw)

    monkeypatch.setattr(repeat, "seen_unseen", spy)
    permutation.known_identity_null(a, b, "Dementia_vs_Normal", "logreg", n_perm=3,
                                    search=False)  # fmt: skip
    assert len({p for p, _ in seen}) == 1  # same people in every permutation
    assert all(c == seen[0][1] for _, c in seen)  # same class counts
