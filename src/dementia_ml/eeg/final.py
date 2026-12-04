"""Final evaluation of analysis plan v2: every model is fitted first (phase A, no locked data),
then the locked sets are opened once and only scoring runs (phase B). The only fits after
the opening are one-feature logistic regressions: the age-only models (``age_probs`` and the
age-only transfers) and the calibration slope inside ``official_split``.

Before any fit, a test run checks that neither locked set was opened; a preflight on
metadata then checks the conditions phase B depends on (ages present, identical feature
columns in CAUEEG and ds004504, windows for every recording), and the lockbox is checked
again right before opening. In phase B an error in one comparison is recorded as
``{"error": ...}`` and the run goes on (a deviation to decide with Michele, plan v2 §8).

``part="validation"`` is the rehearsal: the identical code path with the validation split
standing in for the test set and no lockbox. ds004504 as the external test of a CAUEEG model
is locked, so in the rehearsal the forward transfer is scored on a stand-in: ds004504 with
labels permuted between persons (``REHEARSAL_SEED``); those numbers are not results.
Aggregates only; the JSON is rewritten after every comparison.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import pandas as pd

from dementia_ml import paths, provenance
from dementia_ml.eeg import caueeg, cohorts, leakage, lockbox, models, permutation, transfer

LOCKED = ["caueeg_test", "ds004504_external"]
REHEARSAL_SEED = 20261203


def _write(path: Path, out: dict) -> None:
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False))


def _safe(fn: Callable[[], dict]) -> dict:
    """Phase B: one failing comparison is recorded, not fatal."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - recorded for the deviation report
        return {"error": f"{type(e).__name__}: {e}"}


def _to_cpu(fits: dict) -> None:
    """End of phase A: fitted networks leave the GPU."""
    for est in fits.values():
        if hasattr(est, "to_cpu"):
            est.to_cpu()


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


def _features(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in leakage.META]


def _preflight(F: dict, external: pd.DataFrame, overlap: set, tasks: list, W=None,
               wext=None) -> dict:  # fmt: skip
    """Metadata checks before any locked set is opened; returns the class counts per set."""
    if _features(F["train"]) != _features(external):
        raise ValueError("feature columns differ between CAUEEG and ds004504")
    for name, d in (("test", F["test"]), ("test_no", F["test_no"]), ("train", F["train"]),
                    ("external", external)):  # fmt: skip
        missing = int(d.age.isna().groupby(d.recording).any().sum())
        if missing:
            raise ValueError(f"age missing for {missing} recordings in {name}")
    if W is not None:
        for name, a, b in (("test", F["test"], W["test"]), ("external", external, wext)):
            lost = set(a.recording) - set(b.recording)
            if lost:
                raise ValueError(f"{len(lost)} {name} recordings have no windows")
    counts: dict = {}
    for task in tasks:
        for name, d in (("test", F["test"]), ("test_no", F["test_no"]),
                        ("overlap_only", F["test"][F["test"].recording.isin(overlap)])):  # fmt: skip
            sub, _ = leakage._subset(d, task)
            counts.setdefault(task, {})[name] = leakage._counts(sub)
    return counts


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
    repo = repo or paths.REPO_ROOT
    if part == "test":  # refuse before hours of fitting
        lockbox.check(LOCKED, repo=repo, log=log)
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

    # forward transfer target: the real ds004504 only in the test run
    if part == "test":
        fwd_ext, fwd_wext = external, wext
    else:
        fwd_ext = permutation.permute_units(external, "person", REHEARSAL_SEED)
        fwd_wext = None if wext is None else permutation.permute_units(
            wext, "person", REHEARSAL_SEED)  # fmt: skip

    def tables(key):
        eeg = specs[key]["name"] == "eegnet"
        return (W, wext, fwd_wext) if eeg else (F, external, fwd_ext)

    def model_of(key):
        return models.make_model(specs[key], store, seed)

    # --- phase A: fit everything (no locked data is read) --------------------------------
    preflight = _preflight(F, external, overlap, cfg["tasks"], W, wext)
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
        T, ext, _ = tables(key)
        for feat in ("eeg", "eeg_age") if specs[key]["name"] != "eegnet" else ("eeg",):
            age = feat == "eeg_age"
            fits["fwd", key, feat] = leakage.fit_for(T["fwd_train"], tt, m, seed, s, age)
            fits["rev", key, feat] = leakage.fit_for(ext, tt, m, seed, s, age)
            fits["rev_home", key, feat] = transfer.home_probs(ext, tt, m, feat, seed, s)
    fits["rev_home", "age"] = transfer.home_probs(external, tt, features="age", seed=seed)
    _to_cpu(fits)
    name = "final_aggregate.json" if part == "test" else "final_rehearsal_aggregate.json"
    path = paths.results_dir("caueeg", out_root) / name
    out: dict = {
        "plan": "docs/analysis_plan_eeg_leakage_v2.md", "part": part, "preflight": preflight,
        "official_split": {}, "h1_age_only_contrast": {}, "age_increment": {},
        "select_on_test": {}, "transfer_forward": {}, "transfer_reverse": {},
        "provenance": provenance.block("caueeg+ds004504", caueeg.data_version(root), cfg, seed),
    }  # fmt: skip
    if part != "test":
        out["rehearsal_external"] = (
            f"stand-in: ds004504 with labels permuted between persons (seed {REHEARSAL_SEED}) "
            "for the forward transfer; development data, not results"
        )

    # --- phase B: open the locked sets once, then score only ------------------------------
    if part == "test":
        lockbox.check(LOCKED, repo=repo, log=log)
        for locked in LOCKED:
            lockbox.open(locked, repo=repo, log=log)
    for task in cfg["tasks"]:
        for key in cfg["official_models"]:
            m, s = model_of(key)
            T = tables(key)[0]
            out["official_split"][f"{task}/{key}"] = _safe(lambda T=T, m=m, s=s, key=key, task=task:
                leakage.official_split(
                    T["train"], T["test"], overlap, task, m, seed, s, n_boot,
                    fitted=fits["official", task, key, False],
                ))  # fmt: skip
            _write(path, out)

        def h1(task=task):
            recs, y, p = leakage.age_probs(F["train"], F["test"], task)
            return leakage.overlap_contrast(
                y, p, pd.Series(recs).isin(overlap).to_numpy(), n_boot, seed
            )

        out["h1_age_only_contrast"][task] = _safe(h1)
        for key in cfg["age_models"]:
            m, s = model_of(key)
            fitted = {"eeg": fits["official", task, key, False],
                      "eeg_age": fits["official", task, key, True]}  # fmt: skip
            for label, excl in (("no_overlap", overlap), ("standard", None)):
                out["age_increment"].setdefault(label, {})[f"{task}/{key}"] = _safe(
                    lambda m=m, s=s, excl=excl, fitted=fitted, task=task: leakage.age_increment(
                        F["train"], F["test"], task, m, seed, s, n_boot, exclude=excl,
                        fitted=fitted,
                    ))  # fmt: skip
            _write(path, out)
        out["select_on_test"][task] = _safe(lambda task=task: leakage.select_on_test(
            F["train"], F["select_val"], F["test"], task, seed, n_boot,
            candidates=fits["candidates", task],
        ))  # fmt: skip
        _write(path, out)
    out["transfer_reverse"] = {"no_overlap": {}, "standard": {}}
    for key in cfg["transfer_models"]:
        m, s = model_of(key)
        T, ext, f_ext = tables(key)
        feats_of = ("eeg", "eeg_age") if specs[key]["name"] != "eegnet" else ("eeg",)
        for feat in feats_of:
            out["transfer_forward"][f"{key}/{feat}"] = _safe(
                lambda T=T, f_ext=f_ext, m=m, s=s, feat=feat, key=key: transfer.transfer(
                    T["fwd_train"], f_ext, tt, m, feat, seed, s, n_boot,
                    home_test_df=T["test_no"], fitted=fits["fwd", key, feat],
                ))  # fmt: skip
            for label, target in (("no_overlap", "test_no"), ("standard", "test")):
                out["transfer_reverse"][label][f"{key}/{feat}"] = _safe(
                    lambda T=T, ext=ext, m=m, s=s, feat=feat, key=key, target=target:
                    transfer.transfer(
                        ext, T[target], tt, m, feat, seed, s, n_boot,
                        fitted=fits["rev", key, feat], home=fits["rev_home", key, feat],
                    ))  # fmt: skip
            _write(path, out)
    out["transfer_forward"]["age"] = _safe(lambda: transfer.transfer(
        F["fwd_train"], fwd_ext, tt, features="age", seed=seed, n_boot=n_boot,
        home_test_df=F["test_no"],
    ))  # fmt: skip
    for label, target in (("no_overlap", "test_no"), ("standard", "test")):
        out["transfer_reverse"][label]["age"] = _safe(lambda target=target: transfer.transfer(
            external, F[target], tt, features="age", seed=seed, n_boot=n_boot,
            home=fits["rev_home", "age"],
        ))  # fmt: skip
    _write(path, out)
    return path
