"""Known-identity repeat test: ds004504 (eyes closed) -> ds006036 (same people, eyes open
with photic stimulation). Analysis plan, secondary comparison 6.

A model trained on the first recording of some people is scored on the second recording of
people it has seen (their first recording was in training) and of people it has not. Person
and condition change together; this is a limit of the design.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from dementia_ml import paths, provenance
from dementia_ml.eeg import leakage
from dementia_ml.eval import bootstrap


def _person_profiles(df: pd.DataFrame) -> pd.DataFrame:
    feat = df.drop(columns=[c for c in leakage.META if c in df.columns]).columns
    p = df.groupby("person")[list(feat)].mean()
    return (p - p.mean()) / p.std(ddof=0).replace(0, 1)


def pairing_check(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """How often the second recording's mean feature profile is closest (Pearson r) to the
    first recording of the person with the same ID. Aggregates only."""
    A, B = _person_profiles(a), _person_profiles(b)
    common = sorted(set(A.index) & set(B.index))
    A, B = A.loc[common], B.loc[common]
    r = np.corrcoef(B.to_numpy(), A.to_numpy())[: len(B), len(B) :]
    own = np.diag(r)
    ranks = (r > own[:, None]).sum(axis=1) + 1
    return {"n": len(common), "top1": float(np.mean(ranks == 1)),
            "mean_rank": float(ranks.mean()), "chance_top1": 1 / len(common)}  # fmt: skip


def seen_unseen(
    a: pd.DataFrame, b: pd.DataFrame, task: str = "Dementia_vs_Normal", model="logreg",
    seed: int = 0, search: bool = True, n_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Per person (sorted): y, seen and unseen probability on ``b``, and the internal
    (held-out) probability on ``a``. Folds grouped by person on ``a``; *unseen* comes from
    the model of the fold that held the person out, *seen* from the model of the next fold,
    which had their ``a`` recording in training (one model each, so neither is an ensemble)."""
    da, _ = leakage._subset(a, task)
    db, _ = leakage._subset(b, task)
    persons = sorted(set(da.person) & set(db.person))
    da = da[da.person.isin(persons)].reset_index(drop=True)
    ya = leakage._subset(da, task)[1]
    db = db[db.person.isin(persons)].reset_index(drop=True)
    label = da.groupby("person").label.first()
    if not (db.groupby("person").label.first() == label).all():
        raise ValueError("the two cohorts disagree on a person's label")

    Xa, Xb, groups = leakage._X(da), leakage._X(db), da.person.to_numpy()
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(cv.split(Xa, ya, groups))
    fold_of = {p: k for k, (_, te) in enumerate(folds) for p in set(groups[te])}
    pred_b = []  # per fold: Series person -> mean probability on b
    internal = pd.Series(index=persons, dtype=float)
    for tr, te in folds:
        est = leakage._fit(leakage._estimator(model, seed, search), Xa[tr], ya[tr], groups[tr])
        pb = pd.Series(leakage._proba(est, Xb, True), index=db.person)
        pred_b.append(pb.groupby(level=0).mean())
        pa = pd.Series(leakage._proba(est, Xa[te], True), index=groups[te])
        internal.update(pa.groupby(level=0).mean())

    y = (label.loc[persons] == leakage.TASKS[task][1]).astype(int).to_numpy()
    unseen = np.array([pred_b[fold_of[p]][p] for p in persons])
    seen = np.array([pred_b[(fold_of[p] + 1) % n_splits][p] for p in persons])
    return y, seen, unseen, internal.loc[persons].to_numpy()


def known_identity(
    a: pd.DataFrame, b: pd.DataFrame, task: str = "Dementia_vs_Normal", model="logreg",
    seed: int = 0, search: bool = True, n_boot: int = 1000, n_splits: int = 5,
) -> dict:  # fmt: skip
    """Seen versus unseen AUC on ``b`` (see ``seen_unseen``). Paired bootstrap over people."""
    y, seen, unseen, p_int = seen_unseen(a, b, task, model, seed, search, n_splits)
    persons = leakage._subset(a, task)[0].groupby("person").label.first()
    persons = persons[persons.index.isin(set(leakage._subset(b, task)[0].person))]

    def fn(i):
        return leakage._auc(y[i], seen[i]), leakage._auc(y[i], unseen[i])

    pair = bootstrap.paired_ci(fn, n=len(y), n_boot=n_boot, seed=seed)
    auc = {"seen": pair["leaky"], "unseen": pair["safe"], "inflation": pair["inflation"],
           "n_boot_valid": pair.get("n_boot_valid")}  # fmt: skip
    return {
        "task": task, "model": leakage.model_name(model),
        "search": leakage.uses_search(model, search), "n_splits": n_splits,
        "n_persons": len(y), "class_counts": persons.value_counts().astype(int).to_dict(),
        "auc": auc,
        "internal_unseen_auc": leakage._ci(lambda i: leakage._auc(y[i], p_int[i]),
                                           len(y), n_boot, seed),
    }  # fmt: skip


def run(cfg: dict, a: pd.DataFrame, b: pd.DataFrame, out_root: Path | None = None,
        data_version: str = "unknown") -> Path:  # fmt: skip
    """Pairing check plus the known-identity test for each model; aggregates only."""
    out = {
        "pairing_check": pairing_check(a, b),
        "known_identity": {
            m: known_identity(a, b, cfg["task"], m, cfg["seed"], cfg["search"], cfg["n_boot"])
            for m in cfg["models"]
        },
        "provenance": provenance.block("ds004504+ds006036", data_version, cfg, cfg["seed"]),
    }
    path = paths.results_dir("open", out_root) / "eeg_repeat_ds006036.json"
    path.write_text(json.dumps(out, indent=2))
    return path


def run_v2(
    cfg: dict, a: pd.DataFrame, b: pd.DataFrame, windows: tuple | None = None,
    out_root: Path | None = None, data_version: str = "unknown",
) -> Path:  # fmt: skip
    """Analysis plan v2 on ds004504 -> ds006036: the known-identity test for the added
    models and the person-level label permutation (H2). ``windows`` = ((Xa, meta_a),
    (Xb, meta_b)) when EEGNet is among the models. Aggregates only."""
    from dementia_ml.eeg import models, permutation

    specs, seed = cfg["models"], cfg["seed"]
    store, wa, wb = None, None, None
    if windows is not None:
        from dementia_ml.eeg import deep

        store, (wa, wb) = deep.stack(list(windows))

    def tables(key):
        return (wa, wb) if specs[key]["name"] == "eegnet" else (a, b)

    out: dict = {"plan": "docs/analysis_plan_eeg_leakage_v2.md", "known_identity": {},
                 "known_identity_null": {}}  # fmt: skip
    for key in cfg["identity_models"]:
        model, search = models.make_model(specs[key], store, seed)
        out["known_identity"][key] = known_identity(
            *tables(key), cfg["task"], model, seed, search, cfg["n_boot"]
        )
    for key in cfg["null_models"]:
        model, search = models.make_model(specs[key], store, seed)
        out["known_identity_null"][key] = permutation.known_identity_null(
            a, b, cfg["task"], model, cfg["n_perm"], seed, search
        )
    out["provenance"] = provenance.block("ds004504+ds006036", data_version, cfg, seed)
    path = paths.results_dir("open", out_root) / "eeg_repeat_v2.json"
    path.write_text(json.dumps(out, indent=2))
    return path
