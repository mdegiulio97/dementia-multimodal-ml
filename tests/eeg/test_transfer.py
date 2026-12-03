import json

import numpy as np
import pandas as pd

from dementia_ml.eeg import transfer


def _cohort(n_rec, seed, prefix, signal=2.0, shuffle=False, ftd=0):
    rng = np.random.default_rng(seed)
    labels = ["Dementia" if r % 2 else "Normal" for r in range(n_rec)] + ["FTD"] * ftd
    if shuffle:
        labels = list(rng.permutation(labels))
    rows = []
    for r, label in enumerate(labels):
        for _ in range(8):
            f = rng.normal(0, 1, 4)
            f[0] += signal * (r % 2)
            rows.append({"recording": f"{prefix}{r:03d}", "person": f"{prefix}{r:03d}",
                         "label": label, "age": 60.0 + 8 * (r % 2) + rng.normal(0, 4),
                         **{f"x{i}": v for i, v in enumerate(f)}})  # fmt: skip
    return pd.DataFrame(rows)


def test_transfer_recovers_signal():
    out = transfer.transfer(_cohort(40, 0, "a"), _cohort(30, 1, "b"), search=False, n_boot=100)
    assert out["external"]["auc"]["estimate"] > 0.8
    assert out["fails"] is False
    assert {"estimate", "ci_low", "ci_high"} <= out["drop"].keys()
    assert "b000" not in json.dumps(out)


def test_transfer_fails_on_noise():
    ext = _cohort(30, 1, "b", signal=2.0, shuffle=True)
    ext["x0"] = np.random.default_rng(5).normal(0, 1, len(ext))
    out = transfer.transfer(_cohort(40, 0, "a"), ext, search=False, n_boot=100)
    assert out["fails"] is True


def test_transfer_drops_ftd():
    out = transfer.transfer(_cohort(40, 0, "a"), _cohort(30, 1, "b", ftd=6), search=False,
                            n_boot=50)  # fmt: skip
    assert out["n_external"] == 30
    assert set(out["class_counts_external"]) == {"Normal", "Dementia"}


def test_transfer_age_features():
    out = transfer.transfer(_cohort(40, 0, "a"), _cohort(30, 1, "b"), features="age", n_boot=50)
    assert out["model"] == "age" and out["features"] == "age"
    assert out["external"]["auc"]["estimate"] > 0.6


def test_transfer_home_cv_when_no_home_test():
    out = transfer.transfer(_cohort(40, 0, "a"), _cohort(30, 1, "b"), search=False, n_boot=50)
    h = out["home"]
    assert h["ci_low"] <= h["estimate"] <= h["ci_high"]


def test_transfer_home_test_and_eeg_age():
    out = transfer.transfer(_cohort(40, 0, "a"), _cohort(30, 1, "b"), features="eeg_age",
                            search=False, n_boot=50, home_test_df=_cohort(20, 2, "c"))  # fmt: skip
    assert out["features"] == "eeg_age" and out["home"]["estimate"] > 0.7


def test_transfer_single_class_external_not_estimable():
    ext = _cohort(30, 1, "b")
    out = transfer.transfer(_cohort(40, 0, "a"), ext[ext.label == "Dementia"], search=False,
                            n_boot=20)  # fmt: skip
    assert "not_estimable" in out and out["fails"] is None


def _table3(n_rec=30, n_ep=6, seed=0, prefix="c"):
    """Three-class epoch table (Normal, MCI, Dementia cycling) with a weak label signal."""
    rng = np.random.default_rng(seed)
    classes = ["Normal", "MCI", "Dementia"]
    rows = []
    for r in range(n_rec):
        k = r % 3
        for _ in range(n_ep):
            f = rng.normal(0, 1, 5)
            f[0] += k
            rows.append({"recording": f"{prefix}{r:03d}", "person": f"{prefix}{r:03d}",
                         "label": classes[k], "age": 60.0 + 5 * k + rng.normal(0, 3),
                         **{f"x{i}": v for i, v in enumerate(f)}})  # fmt: skip
    return pd.DataFrame(rows)


def test_transfer_3class_external_missing_a_class_is_not_estimable():
    train = _table3(60, seed=1, prefix="t")
    ext = _table3(30, seed=2, prefix="e")
    ext = ext[ext.label != "MCI"]
    out = transfer.transfer(train, ext, "3class", "logreg", "eeg", search=False, n_boot=20)
    assert "not_estimable" in out and out["fails"] is None
