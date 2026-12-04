"""Leaky versus leakage-safe evaluation on identical features and models.

Every function takes epoch tables from ``cohorts.feature_table`` (columns recording,
person, label, age + features) and returns a JSON-serialisable dict of aggregates:
no recording identifiers and no per-recording predictions leave this module.
"""

import itertools

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold

from dementia_ml.eeg import nested
from dementia_ml.eval import bootstrap, metrics

META = ("recording", "person", "label", "age")
TASKS: dict[str, tuple[list[str], str | None]] = {
    "3class": (["Normal", "MCI", "Dementia"], None),
    "MCI_vs_Normal": (["Normal", "MCI"], "MCI"),
    "Dementia_vs_Normal": (["Normal", "Dementia"], "Dementia"),
}


# --- helpers -------------------------------------------------------------------------


def _subset(df: pd.DataFrame, task: str) -> tuple[pd.DataFrame, np.ndarray]:
    classes, positive = TASKS[task]
    d = df[df.label.isin(classes)].reset_index(drop=True)
    y = (d.label == positive).astype(int).to_numpy() if positive else d.label.map(
        {c: i for i, c in enumerate(classes)}).to_numpy()  # fmt: skip
    return d, y


def _X(d: pd.DataFrame, age: bool = False) -> np.ndarray:
    """Feature matrix; with ``age`` the age column is appended last (analysis plan v2, 5)."""
    feats = d.drop(columns=[c for c in META if c in d.columns])
    if age and list(feats.columns) == ["win"]:
        raise ValueError("EEGNet receives no age (analysis plan v2, section 4)")
    X = feats.to_numpy(dtype=float)
    if not age:
        return X
    missing = int(d.age.isna().sum())
    if missing:
        raise ValueError(f"age missing for {missing} rows")
    return np.column_stack([X, d.age.to_numpy(dtype=float)])


Model = str | BaseEstimator


def model_name(model: Model) -> str:
    return model if isinstance(model, str) else getattr(model, "name", type(model).__name__)


def uses_search(model: Model, search: bool) -> bool:
    """k-NN and estimator objects are never searched."""
    return bool(search) and isinstance(model, str) and model != "knn"


def _estimator(model: Model, seed: int, search: bool):
    if not isinstance(model, str):
        return model
    if uses_search(model, search):
        return nested.make_search(model, seed)
    return nested.fixed_model(model, seed)


def _fit(est, X, y, groups):
    est = clone(est)
    if isinstance(est, GridSearchCV):
        return est.fit(X, y, groups=groups)
    return est.fit(X, y)


def _proba(est, X, binary: bool) -> np.ndarray:
    p = est.predict_proba(X)
    return p[:, 1] if binary else p


def _auc(y, p) -> float:
    if p.ndim == 1:
        return metrics.auc(y, p)
    return float(roc_auc_score(y, p, multi_class="ovr", labels=range(p.shape[1])))


def _pred(p) -> np.ndarray:
    return (p >= 0.5).astype(int) if p.ndim == 1 else p.argmax(axis=1)


def _acc(y, p) -> float:
    return float(accuracy_score(y, _pred(p)))


def _bacc(y, p) -> float:
    return metrics.balanced_accuracy(y, _pred(p))


def _by_recording(d: pd.DataFrame, y: np.ndarray, prob: np.ndarray):
    """Mean epoch probability per recording; returns (recordings, y_rec, p_rec)."""
    frame = pd.DataFrame(prob.reshape(len(d), -1), index=d.recording)
    p_rec = frame.groupby(level=0, sort=True).mean()
    y_rec = pd.Series(y, index=d.recording).groupby(level=0, sort=True).first()
    p = p_rec.to_numpy()
    return p_rec.index.to_numpy(), y_rec.to_numpy(), p[:, 0] if p.shape[1] == 1 else p


def _ci(fn, n, n_boot, seed) -> dict:
    est, lo, hi = bootstrap.ci(fn, n=n, n_boot=n_boot, seed=seed)
    return {"estimate": est, "ci_low": lo, "ci_high": hi}


def _counts(d: pd.DataFrame) -> dict:
    return d.groupby("label").recording.nunique().astype(int).to_dict()


def _header(task, model, d, search=None) -> dict:
    out = {"task": task, "model": model_name(model), "classes": TASKS[task][0],
           "n_recordings": int(d.recording.nunique()), "n_epochs": int(len(d)),
           "class_counts": _counts(d)}  # fmt: skip
    if search is not None:
        out["search"] = uses_search(model, search)
    return out


def _cv_safe(d, y, model, seed, search, n_splits=5, age=False) -> np.ndarray:
    """Epoch probabilities from folds grouped by person, everything fitted inside folds."""
    binary = _is_binary(y)
    X, groups = _X(d, age), d.person.to_numpy()
    prob = np.zeros((len(d),) if binary else (len(d), len(np.unique(y))))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, groups):
        est = _fit(_estimator(model, seed, search), X[tr], y[tr], groups[tr])
        prob[te] = _proba(est, X[te], binary)
    return prob


def _all_classes(y, n_classes: int) -> bool:
    """Every class of the task is present (AUC is undefined otherwise; plan v2, 6)."""
    return len(np.unique(y)) >= n_classes


def _is_binary(y) -> bool:
    return len(np.unique(y)) == 2


# --- leakage arms --------------------------------------------------------------------


def epoch_arms(d, y, model, seed: int, search: bool, n_splits: int = 5):
    """(leaky, safe) epoch probabilities: stratified folds over epochs, and folds grouped
    by person with everything fitted inside folds."""
    binary = _is_binary(y)
    X = _X(d)
    leaky = np.zeros((len(d),) if binary else (len(d), len(np.unique(y))))
    epoch_groups = np.arange(len(d))
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        est = _fit(_estimator(model, seed, search), X[tr], y[tr], epoch_groups[tr])
        leaky[te] = _proba(est, X[te], binary)
    return leaky, _cv_safe(d, y, model, seed, search, n_splits)


def epoch_vs_recording(
    df: pd.DataFrame, task: str, model: str, seed: int = 0, search: bool = True,
    n_boot: int = 1000, n_splits: int = 5,
) -> dict:  # fmt: skip
    """Leaky: folds over epochs, metric over epochs. Safe: folds by person, metric over recordings."""
    d, y = _subset(df, task)
    leaky, safe = epoch_arms(d, y, model, seed, search, n_splits)
    recs, y_rec, p_rec = _by_recording(d, y, safe)
    rows = {r: np.flatnonzero(d.recording.to_numpy() == r) for r in recs}
    rec_rows = [rows[r] for r in recs]

    def pair(metric):
        def fn(i):
            ep = np.concatenate([rec_rows[k] for k in i])
            return metric(y[ep], leaky[ep]), metric(y_rec[i], p_rec[i])

        return bootstrap.paired_ci(fn, n=len(recs), n_boot=n_boot, seed=seed)

    return {**_header(task, model, d, search), "auc": pair(_auc), "balanced_accuracy": pair(_bacc)}


def selection_outside(
    df: pd.DataFrame, task: str, model: str, seed: int = 0, n_boot: int = 1000, n_splits: int = 5
) -> dict:
    """Leaky: scaling, selection and search fitted on all rows, then grouped CV of the
    classifier only. Safe: the whole nested pipeline inside each fold."""
    d, y = _subset(df, task)
    binary = _is_binary(y)
    X, groups = _X(d), d.person.to_numpy()
    search = _fit(nested.make_search(model, seed), X, y, groups)
    best = search.best_estimator_
    Xt = best[:-1].transform(X)
    leaky = np.zeros((len(d),) if binary else (len(d), len(np.unique(y))))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in cv.split(Xt, y, groups):
        clf = clone(best[-1]).fit(Xt[tr], y[tr])
        leaky[te] = _proba(clf, Xt[te], binary)
    safe = _cv_safe(d, y, model, seed, True, n_splits)
    recs, y_rec, p_leaky = _by_recording(d, y, leaky)
    _, _, p_safe = _by_recording(d, y, safe)

    def fn(i):
        return _auc(y_rec[i], p_leaky[i]), _auc(y_rec[i], p_safe[i])

    return {
        **_header(task, model, d, True),
        "best_params_all_rows": {k: str(v) for k, v in search.best_params_.items()},
        "auc": bootstrap.paired_ci(fn, n=len(recs), n_boot=n_boot, seed=seed),
    }


def _calibration(y, p) -> dict:
    out = {"brier": metrics.brier(y, p)}
    if p.ndim == 1:
        a, b = metrics.calibration_intercept_slope(y, p)
        out.update(intercept=a, slope=b)
    return out


def fit_for(
    train_df: pd.DataFrame, task: str, model: Model, seed: int = 0, search: bool = True,
    age: bool = False,
):  # fmt: skip
    """The estimator fitted on the training recordings of ``task``."""
    dtr, ytr = _subset(train_df, task)
    return _fit(_estimator(model, seed, search), _X(dtr, age), ytr, dtr.person.to_numpy())


def official_split(
    train_df: pd.DataFrame, test_df: pd.DataFrame, overlap: set[str], task: str, model: str,
    seed: int = 0, search: bool = True, n_boot: int = 1000, age: bool = False, fitted=None,
) -> dict:  # fmt: skip
    """Fit on train; metrics on all test recordings, without the overlapping ones, and on
    the overlapping ones alone. Inflation = all - no-overlap (paired over test recordings).
    With ``age`` the age column is a feature too. ``fitted`` skips the fit."""
    dtr, ytr = _subset(train_df, task)
    dte, yte = _subset(test_df, task)
    binary = _is_binary(ytr)
    est = fitted if fitted is not None else fit_for(train_df, task, model, seed, search, age)
    recs, y_rec, p_rec = _by_recording(dte, yte, _proba(est, _X(dte, age), binary))
    is_ov = np.isin(recs, list(overlap))
    sets = {"all": np.ones(len(recs), bool), "no_overlap": ~is_ov, "overlap_only": is_ov}
    out = {**_header(task, model, dtr, search), "age": age,
           "n_test": {k: int(m.sum()) for k, m in sets.items()}}  # fmt: skip
    for name, m in sets.items():
        yy, pp = y_rec[m], p_rec[m]
        if not _all_classes(yy, len(TASKS[task][0])):  # metrics undefined on this subset
            out[name] = {"auc": None, "accuracy": None, "balanced_accuracy": None,
                         "calibration": None}  # fmt: skip
            continue
        out[name] = {
            "auc": _ci(lambda i, yy=yy, pp=pp: _auc(yy[i], pp[i]), int(m.sum()), n_boot, seed),
            "accuracy": _acc(yy, pp),
            "balanced_accuracy": _bacc(yy, pp),
            "calibration": _calibration(yy, pp),
        }

    out["overlap_contrast"] = overlap_contrast(y_rec, p_rec, is_ov, n_boot, seed)

    def fn(i):
        keep = i[~is_ov[i]]
        return _auc(y_rec[i], p_rec[i]), _auc(y_rec[keep], p_rec[keep])

    try:
        out["inflation"] = bootstrap.paired_ci(fn, n=len(recs), n_boot=n_boot, seed=seed)[
            "inflation"
        ]
    except ValueError:  # undefined when a subset has a single class
        out["inflation"] = None
    return out


def overlap_contrast(y_rec, p_rec, is_ov, n_boot: int = 1000, seed: int = 0) -> dict:
    """AUC on the overlapping recordings minus AUC on the others, independent bootstrap of
    the two subsets (analysis plan v2, H1). Not estimable if a subset lacks a class."""
    yo, po, yn, pn = y_rec[is_ov], p_rec[is_ov], y_rec[~is_ov], p_rec[~is_ov]
    n_classes = p_rec.shape[1] if p_rec.ndim == 2 else 2
    for name, yy in (("overlap_only", yo), ("no_overlap", yn)):
        if not _all_classes(yy, n_classes):
            return {"not_estimable": f"{name} lacks a class of the task"}
    r = bootstrap.independent_diff_ci(
        lambda i: _auc(yo[i], po[i]), len(yo), lambda i: _auc(yn[i], pn[i]), len(yn), n_boot, seed
    )
    return {"overlap_only": r["a"], "no_overlap": r["b"], "difference": r["difference"],
            "n_boot_valid": r["n_boot_valid"]}  # fmt: skip


def select_candidates(train_df: pd.DataFrame, task: str, seed: int = 0) -> list[dict]:
    """Every model and grid point of the search, fitted on the training recordings."""
    dtr, ytr = _subset(train_df, task)
    Xtr = _X(dtr)
    out = []
    for model in ("logreg", "lgbm"):
        base = nested.make_search(model, seed)
        grid = base.param_grid
        for values in itertools.product(*grid.values()):
            params = dict(zip(grid.keys(), values, strict=True))
            est = clone(base.estimator).set_params(**params).fit(Xtr, ytr)
            out.append({"model": model, "params": params, "est": est})
    return out


def select_on_test(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, task: str,
    seed: int = 0, n_boot: int = 1000, candidates: list[dict] | None = None,
) -> dict:  # fmt: skip
    """Among all models and grid points (fitted on train), the test AUC of the candidate
    chosen by test AUC versus the one chosen by validation AUC. ``candidates`` from
    ``select_candidates`` skips the fitting."""
    if candidates is None:
        candidates = select_candidates(train_df, task, seed)
    dva, yva = _subset(val_df, task)
    dte, yte = _subset(test_df, task)
    binary = TASKS[task][1] is not None
    Xva, Xte = _X(dva), _X(dte)
    cands = []
    for c in candidates:
        _, yv, pv = _by_recording(dva, yva, _proba(c["est"], Xva, binary))
        _, yt, pt = _by_recording(dte, yte, _proba(c["est"], Xte, binary))
        cands.append({"model": c["model"], "params": c["params"], "val": _auc(yv, pv),
                      "test": _auc(yt, pt), "pt": pt})  # fmt: skip
    by_test = max(cands, key=lambda c: c["test"])
    by_val = max(cands, key=lambda c: c["val"])

    def fn(i):
        return _auc(yt[i], by_test["pt"][i]), _auc(yt[i], by_val["pt"][i])

    pair = bootstrap.paired_ci(fn, n=len(yt), n_boot=n_boot, seed=seed)
    describe = lambda c: {"model": c["model"], **{k: str(v) for k, v in c["params"].items()}}  # noqa: E731
    return {
        "task": task, "n_candidates": len(cands), "n_test": int(len(yt)),
        "chosen_on_test": pair["leaky"], "chosen_on_validation": pair["safe"],
        "optimism": pair["inflation"],
        "candidate_on_test": describe(by_test), "candidate_on_validation": describe(by_val),
    }  # fmt: skip


def _per_rec(df: pd.DataFrame, task: str) -> pd.DataFrame:
    d, y = _subset(df, task)
    r = pd.DataFrame({"recording": d.recording, "person": d.person, "age": d.age, "y": y})
    return r.groupby("recording", sort=True).first()


def age_probs(
    train_df: pd.DataFrame, test_df: pd.DataFrame, task: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Age-only logistic regression fitted on train: (recordings sorted, y, probability)."""
    tr, te = _per_rec(train_df, task), _per_rec(test_df, task)
    fit = LogisticRegression(max_iter=1000).fit(tr[["age"]], tr.y)
    return te.index.to_numpy(), te.y.to_numpy(), _proba(fit, te[["age"]], _is_binary(tr.y))


def age_cv_probs(
    df: pd.DataFrame, task: str, seed: int = 0, n_splits: int = 5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Age-only logistic regression, person-grouped CV: (recordings sorted, y, probability)."""
    tr = _per_rec(df, task)
    binary = _is_binary(tr.y)
    model = LogisticRegression(max_iter=1000)
    p = np.zeros((len(tr),) if binary else (len(tr), tr.y.nunique()))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for a, b in cv.split(tr[["age"]], tr.y, tr.person):
        p[b] = _proba(
            clone(model).fit(tr[["age"]].iloc[a], tr.y.iloc[a]), tr[["age"]].iloc[b], binary
        )
    return tr.index.to_numpy(), tr.y.to_numpy(), p


def age_increment(
    train_df: pd.DataFrame, test_df: pd.DataFrame, task: str, model: Model, seed: int = 0,
    search: bool = True, n_boot: int = 1000, exclude: set[str] | None = None,
    fitted: dict | None = None,
) -> dict:  # fmt: skip
    """Age only, EEG and EEG plus age scored on the same test recordings, with paired
    bootstrap increments over age (analysis plan v2, H-age). ``exclude`` drops test
    recordings (e.g. the overlapping ones); ``fitted`` = {"eeg": est, "eeg_age": est}."""
    if exclude:
        test_df = test_df[~test_df.recording.isin(list(exclude))]
    fitted = fitted or {}
    dte, yte = _subset(test_df, task)
    binary = TASKS[task][1] is not None
    recs, y, p_age = age_probs(train_df, test_df, task)
    if not _all_classes(y, len(TASKS[task][0])):
        return {"task": task, "model": model_name(model), "search": uses_search(model, search),
                "n_test": int(len(y)), "not_estimable": "test recordings lack a class"}  # fmt: skip
    probs = {"age_only": p_age}
    for key, age in (("eeg", False), ("eeg_age", True)):
        est = fitted.get(key)
        if est is None:
            est = fit_for(train_df, task, model, seed, search, age)
        r, yy, pp = _by_recording(dte, yte, _proba(est, _X(dte, age), binary))
        if not (np.array_equal(r, recs) and np.array_equal(yy, y)):
            raise RuntimeError("age and EEG predictions are not aligned")
        probs[key] = pp
    out = {"task": task, "model": model_name(model), "search": uses_search(model, search),
           "n_test": int(len(y))}  # fmt: skip
    for key, p in probs.items():
        out[key] = {"auc": _ci(lambda i, p=p: _auc(y[i], p[i]), len(y), n_boot, seed),
                    "accuracy": _acc(y, p), "balanced_accuracy": _bacc(y, p)}  # fmt: skip
    for key in ("eeg", "eeg_age"):
        p = probs[key]

        def fn(i, p=p):
            return _auc(y[i], p[i]), _auc(y[i], p_age[i])

        out[f"{key}_minus_age"] = bootstrap.paired_ci(fn, n=len(y), n_boot=n_boot, seed=seed)[
            "inflation"
        ]
    return out


def age_only(
    train_df: pd.DataFrame, test_df: pd.DataFrame | None, task: str, seed: int = 0,
    n_boot: int = 1000, n_splits: int = 5,
) -> dict:  # fmt: skip
    """Logistic regression on age, one row per recording. Without a test table: grouped CV."""
    if test_df is None:
        _, y, p = age_cv_probs(train_df, task, seed, n_splits)
    else:
        _, y, p = age_probs(train_df, test_df, task)
    return {"task": task, "n_test": int(len(y)),
            "auc": _ci(lambda i: _auc(y[i], p[i]), len(y), n_boot, seed)}  # fmt: skip
