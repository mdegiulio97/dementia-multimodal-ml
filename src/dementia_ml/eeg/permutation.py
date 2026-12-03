"""Label-permutation nulls for identity leakage (analysis plan v2, H2 and the CAUEEG
mechanism; method of Chaibub Neto et al. 2019, doi:10.1038/s41746-019-0178-x).

Labels are permuted between units (persons or recordings) with class counts kept, every
row of a unit sharing its new label. Permutation p shuffles with seed ``seed + 1 + p``;
folds and models keep ``seed``, so every permutation reuses the real analysis' folds and
pipeline. Aggregates only.
"""

import numpy as np
import pandas as pd

from dementia_ml.eeg import leakage, repeat


def _shuffled_map(labels: pd.Series, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return dict(zip(labels.index, rng.permutation(labels.to_numpy()), strict=True))


def permute_units(df: pd.DataFrame, unit: str, seed: int) -> pd.DataFrame:
    """Copy of ``df`` with labels permuted between values of ``unit``."""
    labels = df.groupby(unit, sort=True).label.first()
    out = df.copy()
    out["label"] = df[unit].map(_shuffled_map(labels, seed))
    return out


def permute_pair(a: pd.DataFrame, b: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One person -> label map applied to both cohorts (same people in both)."""
    la = a.groupby("person", sort=True).label.first()
    lb = b.groupby("person", sort=True).label.first()
    common = la.index.intersection(lb.index)
    if not (la.loc[common] == lb.loc[common]).all():
        raise ValueError("the two cohorts disagree on a person's label")
    mapping = _shuffled_map(la, seed)
    pa, pb = a.copy(), b.copy()
    pa["label"] = a.person.map(mapping)
    pb["label"] = b.person.map(mapping).fillna(b.label)
    return pa, pb


def _summary(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"median": float(np.median(v)), "p2_5": float(np.quantile(v, 0.025)),
            "p97_5": float(np.quantile(v, 0.975))}  # fmt: skip


def known_identity_null(
    a: pd.DataFrame, b: pd.DataFrame, task: str, model, n_perm: int, seed: int = 0,
    search: bool = True, n_splits: int = 5,
) -> dict:  # fmt: skip
    """d_p = AUC on seen people - AUC on unseen people under person-level random labels.
    Labels are permuted only among the people of the task's classes (e.g. AD and CN, not
    FTD), so every permutation analyses the same people as the real analysis."""
    classes = leakage.TASKS[task][0]
    a, b = a[a.label.isin(classes)], b[b.label.isin(classes)]

    def d_of(x, y_):
        y, seen, unseen, _ = repeat.seen_unseen(x, y_, task, model, seed, search, n_splits)
        s, u = leakage._auc(y, seen), leakage._auc(y, unseen)
        return s, u, s - u

    _, _, observed = d_of(a, b)
    draws = np.array([d_of(*permute_pair(a, b, seed + 1 + p)) for p in range(n_perm)])
    d = draws[:, 2]
    return {
        "task": task, "model": leakage.model_name(model),
        "search": leakage.uses_search(model, search), "n_perm": n_perm,
        "d": _summary(d), "seen_auc": _summary(draws[:, 0]), "unseen_auc": _summary(draws[:, 1]),
        "share_d_positive": float(np.mean(d > 0)), "observed_d": float(observed),
        "share_null_ge_observed": float(np.mean(d >= observed)),
    }  # fmt: skip


def epoch_null(
    df: pd.DataFrame, task: str, model, n_perm: int, seed: int = 0, search: bool = False,
    n_splits: int = 5,
) -> dict:  # fmt: skip
    """Epoch-level vs recording-level folds under labels permuted between recordings."""

    def arms(x):
        d, y = leakage._subset(x, task)
        leaky, safe = leakage.epoch_arms(d, y, model, seed, search, n_splits)
        _, y_rec, p_rec = leakage._by_recording(d, y, safe)
        e, r = leakage._auc(y, leaky), leakage._auc(y_rec, p_rec)
        return e, r, e - r

    _, _, observed = arms(df)
    draws = np.array([arms(permute_units(df, "recording", seed + 1 + p)) for p in range(n_perm)])
    return {
        "task": task, "model": leakage.model_name(model),
        "search": leakage.uses_search(model, search), "n_perm": n_perm,
        "epoch_auc": _summary(draws[:, 0]), "recording_auc": _summary(draws[:, 1]),
        "inflation": _summary(draws[:, 2]),
        "share_inflation_positive": float(np.mean(draws[:, 2] > 0)),
        "observed_inflation": float(observed),
    }  # fmt: skip
