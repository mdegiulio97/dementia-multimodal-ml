"""Cross-cohort transfer (analysis plan v1 P3 and secondary 5; plan v2 H-ext).

A model fitted on one cohort is scored on its home test set (or by person-grouped
cross-validation when there is none) and on an external cohort. Aggregates only.
"""

from typing import Literal

import pandas as pd

from dementia_ml.eeg import leakage
from dementia_ml.eval import bootstrap

Features = Literal["eeg", "age", "eeg_age"]
FAIL_DROP = 0.10  # analysis plan v1, section 8


def _scored(y, p, n_boot, seed) -> dict:
    return {
        "auc": leakage._ci(lambda i: leakage._auc(y[i], p[i]), len(y), n_boot, seed),
        "accuracy": leakage._acc(y, p),
        "balanced_accuracy": leakage._bacc(y, p),
    }


def _eeg_probs(est, df, task, age):
    d, y = leakage._subset(df, task)
    binary = leakage.TASKS[task][1] is not None
    _, yy, pp = leakage._by_recording(d, y, leakage._proba(est, leakage._X(d, age), binary))
    return yy, pp


def transfer(
    train_df: pd.DataFrame, external_df: pd.DataFrame, task: str = "Dementia_vs_Normal",
    model: leakage.Model = "logreg", features: Features = "eeg", seed: int = 0,
    search: bool = True, n_boot: int = 1000, home_test_df: pd.DataFrame | None = None,
    fitted=None,
) -> dict:  # fmt: skip
    """Home and external AUC of one model; drop = home - external (independent bootstrap)."""
    age = features == "eeg_age"
    if features == "age":
        name, used_search = "age", False
        if home_test_df is None:
            _, yh, ph = leakage.age_cv_probs(train_df, task, seed)
        else:
            _, yh, ph = leakage.age_probs(train_df, home_test_df, task)
        _, ye, pe = leakage.age_probs(train_df, external_df, task)
    else:
        name, used_search = leakage.model_name(model), leakage.uses_search(model, search)
        if home_test_df is None:
            d, y = leakage._subset(train_df, task)
            safe = leakage._cv_safe(d, y, model, seed, search, age=age)
            _, yh, ph = leakage._by_recording(d, y, safe)
        est = fitted if fitted is not None else leakage.fit_for(
            train_df, task, model, seed, search, age
        )  # fmt: skip
        if home_test_df is not None:
            yh, ph = _eeg_probs(est, home_test_df, task, age)
        ye, pe = _eeg_probs(est, external_df, task, age)

    ext = _scored(ye, pe, n_boot, seed)
    drop = bootstrap.independent_diff_ci(
        lambda i: leakage._auc(yh[i], ph[i]), len(yh),
        lambda i: leakage._auc(ye[i], pe[i]), len(ye), n_boot, seed,
    )  # fmt: skip
    a = ext["auc"]
    d_ext, _ = leakage._subset(external_df, task)
    return {
        "task": task, "model": name, "features": features, "search": used_search,
        "n_train": int(leakage._subset(train_df, task)[0].recording.nunique()),
        "n_external": int(len(ye)), "class_counts_external": leakage._counts(d_ext),
        "home": drop["a"], "external": ext, "drop": drop["difference"],
        "fails": bool(a["ci_low"] <= 0.5 <= a["ci_high"]
                      or drop["difference"]["estimate"] >= FAIL_DROP),
    }  # fmt: skip
