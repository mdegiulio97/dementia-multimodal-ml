"""Final evaluation of analysis plan v2: every model is fitted first (phase A, no locked data),
then the locked sets are opened once and only scoring runs (phase B). The only fits after
the opening are the one-feature age-only logistic regressions (age_probs).

``part="validation"`` is the rehearsal: the identical code path with the validation split
standing in for the test set and no lockbox. Aggregates only; the JSON is rewritten after
every comparison.
"""

import json
from pathlib import Path
from typing import Literal

import pandas as pd

from dementia_ml import paths, provenance
from dementia_ml.eeg import caueeg, cohorts, leakage, lockbox, models, transfer


def _write(path: Path, out: dict) -> None:
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False))


def _parts(df: pd.DataFrame, root: Path, part: str) -> dict:
    """Tables for one cohort table (features or windows) and the overlap sets."""
    std, no = caueeg.split(root, "dementia", False), caueeg.split(root, "dementia", True)

    def sel(split, name):
        return df[df.recording.isin(set(split[name].serial))]

    t = {"train": sel(std, "train"), "val": sel(std, "validation"),
         "train_no": sel(no, "train"), "val_no": sel(no, "validation")}  # fmt: skip
    if part == "test":
        t["test"], t["test_no"] = sel(std, "test"), sel(no, "test")
        t["fwd_train"] = pd.concat([t["train_no"], t["val_no"]])
        t["select_val"] = t["val"]
    else:  # rehearsal: validation stands in for the test set
        t["test"], t["test_no"] = t["val"], t["val_no"]
        t["fwd_train"] = t["train_no"]
        t["select_val"] = t["val"]
    return t


def run(
    cfg: dict,
    root: Path | None = None,
    cache: Path | None = None,
    out_root: Path | None = None,
    log: Path | None = None,
    part: Literal["validation", "test"] = "test",
    external: pd.DataFrame | None = None,
    external_windows: tuple | None = None,
    repo: Path | None = None,
) -> Path:
    """``external`` is the ds004504 feature table (AD -> Dementia, CN -> Normal);
    ``external_windows`` its (X, meta) window table when EEGNet is among the models."""
    root = Path(root or caueeg.root())
    seed, n_boot, specs = cfg["seed"], cfg["n_boot"], cfg["models"]
    max_epochs = cfg.get("max_epochs", 60)
    feats = cohorts.feature_table("caueeg", cache, root=root, max_epochs=max_epochs, seed=seed)
    if external is None:
        external = cohorts.feature_table("ds004504", cache, max_epochs=max_epochs, seed=seed)
    F = _parts(feats, root, part)
    overlap = caueeg.overlap_serials(root, "test" if part == "test" else "validation")

    used = set(cfg["official_models"]) | set(cfg["transfer_models"])
    store, W, wext = None, None, None
    if any(specs[k]["name"] == "eegnet" for k in used):
        from dementia_ml.eeg import deep

        sfreq = specs["eegnet"].get("params", {}).get("sfreq", 100.0)
        wc = cohorts.window_table("caueeg", cache, root=root, max_epochs=max_epochs, seed=seed,
                                  sfreq=sfreq)  # fmt: skip
        if external_windows is None:
            external_windows = cohorts.window_table(
                "ds004504", cache, max_epochs=max_epochs, seed=seed, sfreq=sfreq
            )
        store, (wmeta, wext) = deep.stack([wc, external_windows])
        W = _parts(wmeta, root, part)

    def tables(key):
        eeg = specs[key]["name"] == "eegnet"
        return (W, wext) if eeg else (F, external)

    def model_of(key):
        return models.make_model(specs[key], store, seed)

    # --- phase A: fit everything (no locked data is read) --------------------------------
    fits: dict = {}
    for task in cfg["tasks"]:
        for key in cfg["official_models"]:
            m, s = model_of(key)
            fits["official", task, key, False] = leakage.fit_for(tables(key)[0]["train"], task,
                                                                 m, seed, s)  # fmt: skip
        for key in cfg["age_models"]:
            m, s = model_of(key)
            fits["official", task, key, True] = leakage.fit_for(F["train"], task, m, seed, s, True)
        fits["candidates", task] = leakage.select_candidates(F["train"], task, seed)
    tt = cfg["transfer_task"]
    for key in cfg["transfer_models"]:
        m, s = model_of(key)
        T, ext = tables(key)
        for feat in ("eeg", "eeg_age") if specs[key]["name"] != "eegnet" else ("eeg",):
            age = feat == "eeg_age"
            fits["fwd", key, feat] = leakage.fit_for(T["fwd_train"], tt, m, seed, s, age)
            fits["rev", key, feat] = leakage.fit_for(ext, tt, m, seed, s, age)
            fits["rev_home", key, feat] = transfer.home_probs(ext, tt, m, feat, seed, s)
    fits["rev_home", "age"] = transfer.home_probs(external, tt, features="age", seed=seed)

    # --- phase B: open the locked sets once, then score only ------------------------------
    if part == "test":
        lockbox.open("caueeg_test", repo=repo or paths.REPO_ROOT, log=log)
        lockbox.open("ds004504_external", repo=repo or paths.REPO_ROOT, log=log)
    name = "final_aggregate.json" if part == "test" else "final_rehearsal_aggregate.json"
    path = paths.results_dir("caueeg", out_root) / name
    out: dict = {
        "plan": "docs/analysis_plan_eeg_leakage_v2.md", "part": part,
        "official_split": {}, "h1_age_only_contrast": {}, "age_increment": {},
        "select_on_test": {}, "transfer_forward": {}, "transfer_reverse": {},
        "provenance": provenance.block("caueeg+ds004504", caueeg.data_version(root), cfg, seed),
    }  # fmt: skip
    for task in cfg["tasks"]:
        for key in cfg["official_models"]:
            m, s = model_of(key)
            T = tables(key)[0]
            out["official_split"][f"{task}/{key}"] = leakage.official_split(
                T["train"], T["test"], overlap, task, m, seed, s, n_boot,
                fitted=fits["official", task, key, False],
            )  # fmt: skip
            _write(path, out)
        recs, y, p = leakage.age_probs(F["train"], F["test"], task)
        out["h1_age_only_contrast"][task] = leakage.overlap_contrast(
            y, p, pd.Series(recs).isin(overlap).to_numpy(), n_boot, seed
        )
        for key in cfg["age_models"]:
            m, s = model_of(key)
            fitted = {"eeg": fits["official", task, key, False],
                      "eeg_age": fits["official", task, key, True]}  # fmt: skip
            for label, excl in (("no_overlap", overlap), ("standard", None)):
                out["age_increment"].setdefault(label, {})[f"{task}/{key}"] = leakage.age_increment(
                    F["train"], F["test"], task, m, seed, s, n_boot, exclude=excl, fitted=fitted
                )  # fmt: skip
            _write(path, out)
        out["select_on_test"][task] = leakage.select_on_test(
            F["train"], F["select_val"], F["test"], task, seed, n_boot,
            candidates=fits["candidates", task],
        )  # fmt: skip
        _write(path, out)
    for key in cfg["transfer_models"]:
        m, s = model_of(key)
        T, ext = tables(key)
        feats_of = ("eeg", "eeg_age") if specs[key]["name"] != "eegnet" else ("eeg",)
        for feat in feats_of:
            out["transfer_forward"][f"{key}/{feat}"] = transfer.transfer(
                T["fwd_train"], ext, tt, m, feat, seed, s, n_boot, home_test_df=T["test_no"],
                fitted=fits["fwd", key, feat],
            )  # fmt: skip
            for label, target in (("no_overlap", "test_no"), ("standard", "test")):
                out["transfer_reverse"].setdefault(label, {})[f"{key}/{feat}"] = transfer.transfer(
                    ext,
                    T[target],
                    tt,
                    m,
                    feat,
                    seed,
                    s,
                    n_boot,
                    fitted=fits["rev", key, feat],
                    home=fits["rev_home", key, feat],
                )  # fmt: skip
            _write(path, out)
    out["transfer_forward"]["age"] = transfer.transfer(
        F["fwd_train"], external, tt, features="age", seed=seed, n_boot=n_boot,
        home_test_df=F["test_no"],
    )  # fmt: skip
    for label, target in (("no_overlap", "test_no"), ("standard", "test")):
        out["transfer_reverse"][label]["age"] = transfer.transfer(
            external, F[target], tt, features="age", seed=seed, n_boot=n_boot,
            home=fits["rev_home", "age"],
        )  # fmt: skip
    _write(path, out)
    return path
