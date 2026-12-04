import json

import numpy as np
import pandas as pd
import pytest

from dementia_ml.eeg import leakage


def _table(n_rec=40, n_ep=20, signal=0.0, person_dims=30, seed=0, prefix="r"):
    """Epoch table whose features carry a person fingerprint and an optional label signal."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_rec):
        label = "Dementia" if r % 2 else "Normal"
        offset = rng.normal(0, 1, person_dims)
        for _ in range(n_ep):
            f = offset + rng.normal(0, 0.3, person_dims)
            f[0] += signal * (r % 2)
            rows.append(
                {"recording": f"{prefix}{r:03d}", "person": f"{prefix}{r:03d}", "label": label,
                 "age": 60.0 + 10 * (r % 2) + rng.normal(0, 3),
                 **{f"x{i}": v for i, v in enumerate(f)}}
            )  # fmt: skip
    return pd.DataFrame(rows)


@pytest.fixture
def person_table():
    return _table()


@pytest.fixture
def split_tables():
    train = _table(40, 10, signal=2.0, person_dims=5, seed=1, prefix="t")
    test = _table(20, 10, signal=2.0, person_dims=5, seed=2, prefix="s")
    overlap = {f"s{r:03d}" for r in range(5)}
    return train, test, overlap


def test_epoch_split_inflates_on_person_signal(person_table):
    out = leakage.epoch_vs_recording(
        person_table, "Dementia_vs_Normal", "logreg", search=False, n_boot=200
    )
    assert out["auc"]["inflation"]["ci_low"] > 0
    assert out["n_recordings"] == 40 and out["n_epochs"] == 800


def test_selection_outside_reports_both_arms(person_table):
    out = leakage.selection_outside(person_table, "Dementia_vs_Normal", "logreg", n_boot=100)
    assert {"leaky", "safe", "inflation"} <= out["auc"].keys()


def test_official_split_reports_three_sets(split_tables):
    out = leakage.official_split(
        *split_tables, task="Dementia_vs_Normal", model="logreg", search=False, n_boot=100
    )
    assert {"all", "no_overlap", "overlap_only", "inflation"} <= out.keys()
    assert out["n_test"] == {"all": 20, "no_overlap": 15, "overlap_only": 5}
    assert "s00" not in json.dumps(out)


def test_select_on_test_is_at_least_as_good_on_test(split_tables):
    train, test, _ = split_tables
    val = _table(20, 10, signal=2.0, person_dims=5, seed=3, prefix="v")
    out = leakage.select_on_test(train, val, test, "Dementia_vs_Normal", n_boot=100)
    assert out["chosen_on_test"]["estimate"] >= out["chosen_on_validation"]["estimate"]


def test_age_only_uses_one_row_per_recording(split_tables):
    train, test, _ = split_tables
    out = leakage.age_only(train, test, "Dementia_vs_Normal", n_boot=100)
    assert out["n_test"] == 20 and out["auc"]["estimate"] > 0.8


def test_three_class_task(person_table):
    df = person_table.copy()
    df.loc[df.recording.str[-3:].astype(int) % 4 == 0, "label"] = "MCI"
    out = leakage.epoch_vs_recording(df, "3class", "logreg", search=False, n_boot=50)
    assert out["classes"] == ["Normal", "MCI", "Dementia"]


def test_official_split_single_class_subset_gives_null_auc(split_tables):
    train, test, _ = split_tables
    out = leakage.official_split(
        train, test, {"s001"}, task="Dementia_vs_Normal", model="logreg", search=False, n_boot=50
    )
    assert out["overlap_only"]["auc"] is None and out["n_test"]["overlap_only"] == 1


def test_official_split_inflation_null_when_no_overlap_single_class(split_tables):
    train, test, _ = split_tables
    small = test[test.recording.isin(["s000", "s001", "s002"])]
    out = leakage.official_split(
        train,
        small,
        {"s000", "s001"},
        task="Dementia_vs_Normal",
        model="logreg",
        search=False,
        n_boot=50,
    )
    assert out["inflation"] is None


def test_knn_runs_in_epoch_arm_without_search(person_table):
    out = leakage.epoch_vs_recording(
        person_table, "Dementia_vs_Normal", "knn", search=True, n_boot=50
    )
    assert out["search"] is False and out["model"] == "knn"
    assert 0 <= out["auc"]["leaky"]["estimate"] <= 1


def test_X_age_appends_column(person_table):
    d = person_table
    with_age = leakage._X(d, age=True)
    assert with_age.shape[1] == leakage._X(d).shape[1] + 1
    np.testing.assert_array_equal(with_age[:, -1], d.age.to_numpy())


def test_X_age_missing_raises(person_table):
    d = person_table.copy()
    d.loc[0, "age"] = np.nan
    with pytest.raises(ValueError, match="age missing for 1 rows"):
        leakage._X(d, age=True)


def test_official_split_reports_accuracy(split_tables):
    out = leakage.official_split(
        *split_tables, task="Dementia_vs_Normal", model="logreg", search=False, n_boot=50
    )
    assert 0 <= out["all"]["accuracy"] <= 1


def test_official_split_with_age(split_tables):
    out = leakage.official_split(
        *split_tables, task="Dementia_vs_Normal", model="logreg", search=False, n_boot=50, age=True
    )
    assert out["age"] is True


def test_estimator_object_passes_through(split_tables):
    from sklearn.linear_model import LogisticRegression

    est = LogisticRegression(max_iter=1000)
    est.name = "plainlr"
    out = leakage.official_split(*split_tables, task="Dementia_vs_Normal", model=est,
                                 search=True, n_boot=50)  # fmt: skip
    assert out["model"] == "plainlr" and out["search"] is False


def test_overlap_contrast_present(split_tables):
    train, test, _ = split_tables
    overlap = {f"s{r:03d}" for r in range(8)}  # 4 Normal + 4 Dementia
    out = leakage.official_split(
        train, test, overlap, task="Dementia_vs_Normal", model="logreg", search=False, n_boot=100
    )
    c = out["overlap_contrast"]
    assert {"overlap_only", "no_overlap", "difference"} <= c.keys()
    expected = c["overlap_only"]["estimate"] - c["no_overlap"]["estimate"]
    assert abs(c["difference"]["estimate"] - expected) < 1e-12
    assert c["overlap_only"]["estimate"] == out["overlap_only"]["auc"]["estimate"]


def test_overlap_contrast_single_class_not_estimable(split_tables):
    train, test, _ = split_tables
    out = leakage.official_split(
        train, test, {"s001", "s003"}, task="Dementia_vs_Normal", model="logreg", search=False,
        n_boot=50,
    )  # fmt: skip
    assert "not_estimable" in out["overlap_contrast"]


@pytest.fixture
def age_tables():
    """Age separates the classes; the spectral features carry only a person fingerprint."""
    return _table(40, 10, signal=0.0, person_dims=5, seed=3, prefix="t"), _table(
        30, 10, signal=0.0, person_dims=5, seed=4, prefix="s"
    )


def test_age_increment_keys_and_alignment(age_tables):
    out = leakage.age_increment(*age_tables, "Dementia_vs_Normal", "logreg", search=False,
                                n_boot=100)  # fmt: skip
    assert out["n_test"] == 30
    assert out["age_only"]["auc"]["estimate"] > 0.9
    assert out["eeg"]["auc"]["estimate"] < 0.8
    assert abs(out["eeg_age_minus_age"]["estimate"]) < 0.2
    assert {"estimate", "ci_low", "ci_high"} <= out["eeg_minus_age"].keys()
    assert 0 <= out["eeg_age"]["accuracy"] <= 1


def test_age_increment_exclude(age_tables):
    out = leakage.age_increment(*age_tables, "Dementia_vs_Normal", "logreg", search=False,
                                n_boot=50, exclude={"s000", "s001"})  # fmt: skip
    assert out["n_test"] == 28


def test_age_increment_uses_fitted(age_tables):
    train, test = age_tables
    fitted = {
        k: leakage.fit_for(train, "Dementia_vs_Normal", "logreg", search=False, age=a)
        for k, a in (("eeg", False), ("eeg_age", True))
    }

    class NoFit:
        name = "nofit"

        def fit(self, *a, **k):
            raise AssertionError("must not fit")

    out = leakage.age_increment(train, test, "Dementia_vs_Normal", NoFit(), search=False,
                                n_boot=50, fitted=fitted)  # fmt: skip
    assert out["model"] == "nofit"


def test_official_split_uses_fitted(split_tables):
    train, test, overlap = split_tables
    est = leakage.fit_for(train, "Dementia_vs_Normal", "logreg", search=False)
    a = leakage.official_split(train, test, overlap, "Dementia_vs_Normal", "logreg",
                               search=False, n_boot=50)  # fmt: skip
    b = leakage.official_split(train, test, overlap, "Dementia_vs_Normal", "logreg",
                               search=False, n_boot=50, fitted=est)  # fmt: skip
    assert a["all"]["auc"] == b["all"]["auc"]


def test_age_only_matches_age_probs(age_tables):
    train, test = age_tables
    out = leakage.age_only(train, test, "Dementia_vs_Normal", n_boot=50)
    _, y, p = leakage.age_probs(train, test, "Dementia_vs_Normal")
    assert out["auc"]["estimate"] == leakage._auc(y, p)


def test_age_increment_single_class_not_estimable(age_tables):
    train, test = age_tables
    one = test[test.label == "Dementia"]
    out = leakage.age_increment(train, one, "Dementia_vs_Normal", "logreg", search=False,
                                n_boot=20)  # fmt: skip
    assert "not_estimable" in out and out["n_test"] == one.recording.nunique()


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


def test_official_split_3class_overlap_missing_a_class_is_not_estimable():
    train, test = _table3(60, seed=1, prefix="t"), _table3(30, seed=2, prefix="s")
    overlap = {f"s{r:03d}" for r in range(12) if r % 3 != 2}  # Normal and MCI only
    out = leakage.official_split(train, test, overlap, "3class", "logreg", search=False,
                                 n_boot=50)  # fmt: skip
    assert out["overlap_only"]["auc"] is None
    assert "not_estimable" in out["overlap_contrast"]
    assert out["all"]["auc"]["estimate"] > 0.5
    assert "NaN" not in json.dumps(out)


def test_age_increment_3class_missing_a_class_is_not_estimable():
    train = _table3(60, seed=1, prefix="t")
    test = _table3(30, seed=2, prefix="s")
    test = test[test.label != "Dementia"]
    out = leakage.age_increment(train, test, "3class", "logreg", search=False, n_boot=50)
    assert "not_estimable" in out
