"""CAUEEG leakage study (analysis plan in docs/analysis_plan_eeg_leakage.md).

``development`` uses only the CAUEEG training and validation splits and never opens a
locked set. Results are aggregates only; the JSON is rewritten after every comparison so
that a long run leaves partial results.
"""

import json
from pathlib import Path

from dementia_ml import paths, provenance
from dementia_ml.eeg import caueeg, cohorts, leakage, models, permutation


def _write(path: Path, out: dict) -> None:
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False))


def _resume(path: Path, out: dict) -> dict:
    """Reuse the comparisons of an interrupted run with the same data and config."""
    old = json.loads(path.read_text())
    for field in ("dataset_version", "config"):
        if old["provenance"][field] != out["provenance"][field]:
            raise ValueError(f"cannot resume: {field} differs from the partial run")
    resumed = out["provenance"]
    old["provenance"].setdefault("resumed", []).append(
        {k: resumed[k] for k in ("git_commit", "created_utc")}
    )
    return old


def development(
    cfg: dict,
    root: Path | None = None,
    cache: Path | None = None,
    out_root: Path | None = None,
    resume: bool = False,
) -> Path:
    root = Path(root or caueeg.root())
    df = cohorts.feature_table(
        "caueeg", cache, root=root, max_epochs=cfg.get("max_epochs", 60), seed=cfg["seed"]
    )
    std = caueeg.split(root, "dementia", False)
    train = df[df.recording.isin(std["train"].serial)]
    val = df[df.recording.isin(std["validation"].serial)]
    overlap_val = caueeg.overlap_serials(root, "validation")
    seed, n_boot = cfg["seed"], cfg["n_boot"]

    path = paths.results_dir("caueeg", out_root) / "leakage_dev_aggregate.json"
    out: dict = {
        "data": {"n_recordings": int(df.recording.nunique()), "n_epochs": int(len(df)),
                 "n_dropped": int(df.attrs.get("n_dropped", 0)),
                 "train_recordings": int(train.recording.nunique()),
                 "validation_recordings": int(val.recording.nunique())},
        "epoch_vs_recording": {}, "selection_outside": {}, "validation_split": {},
        "age_only_cv": {}, "fixed_sensitivity": {},
        "provenance": provenance.block("caueeg", caueeg.data_version(root), cfg, seed),
    }  # fmt: skip
    if resume and path.exists():
        out = _resume(path, out)
    for task in cfg["tasks"]:
        if task not in out["age_only_cv"]:
            out["age_only_cv"][task] = leakage.age_only(train, None, task, seed, n_boot)
        for model in cfg["models"]:
            key = f"{task}/{model}"
            if key not in out["epoch_vs_recording"]:
                out["epoch_vs_recording"][key] = leakage.epoch_vs_recording(
                    train, task, model, seed, cfg["search"], n_boot
                )
                _write(path, out)
            if key not in out["validation_split"]:
                out["validation_split"][key] = {
                    "note": "development data",
                    **leakage.official_split(
                        train, val, overlap_val, task, model, seed, cfg["search"], n_boot
                    ),
                }
            if key not in out["selection_outside"]:
                out["selection_outside"][key] = leakage.selection_outside(
                    train, task, model, seed, n_boot
                )
            _write(path, out)
            if cfg.get("fixed_sensitivity") and key not in out["fixed_sensitivity"]:
                out["fixed_sensitivity"][key] = leakage.epoch_vs_recording(
                    train, task, model, seed, False, n_boot
                )
                _write(path, out)
    _write(path, out)
    return path


def development_v2(
    cfg: dict,
    root: Path | None = None,
    cache: Path | None = None,
    out_root: Path | None = None,
    resume: bool = False,
) -> Path:
    """Development analyses added by analysis plan v2 (training and validation splits
    only): k-NN and EEGNet on the epoch arms, more models on the validation split, EEG
    plus age on validation, and the recording-level label permutation."""
    root = Path(root or caueeg.root())
    seed, n_boot = cfg["seed"], cfg["n_boot"]
    max_epochs = cfg.get("max_epochs", 60)
    df = cohorts.feature_table("caueeg", cache, root=root, max_epochs=max_epochs, seed=seed)
    std = caueeg.split(root, "dementia", False)
    tr_ids, va_ids = set(std["train"].serial), set(std["validation"].serial)
    feats = {"train": df[df.recording.isin(tr_ids)], "val": df[df.recording.isin(va_ids)]}
    overlap_val = caueeg.overlap_serials(root, "validation")
    specs = cfg["models"]
    wins, store = None, None
    used = set(cfg["epoch_models"]) | set(cfg["validation_models"])
    if any(specs[k]["name"] == "eegnet" for k in used):
        from dementia_ml.eeg import deep

        X, meta = cohorts.window_table(
            "caueeg", cache, root=root, max_epochs=max_epochs, seed=seed,
            sfreq=specs["eegnet"].get("params", {}).get("sfreq", 100.0),
        )  # fmt: skip
        store, (meta,) = deep.stack([(X, meta)])
        wins = {
            "train": meta[meta.recording.isin(tr_ids)],
            "val": meta[meta.recording.isin(va_ids)],
        }

    def data(key, part):
        return wins[part] if specs[key]["name"] == "eegnet" else feats[part]

    path = paths.results_dir("caueeg", out_root) / "leakage_dev_v2_aggregate.json"
    out: dict = {
        "plan": "docs/analysis_plan_eeg_leakage_v2.md",
        "epoch_vs_recording": {}, "validation_split": {}, "age_increment_validation": {},
        "epoch_null": {},
        "provenance": provenance.block("caueeg", caueeg.data_version(root), cfg, seed),
    }  # fmt: skip
    if resume and path.exists():
        out = _resume(path, out)

    for task in cfg["tasks"]:
        for key in cfg["epoch_models"]:
            if specs[key]["name"] == "eegnet" and task not in cfg.get("eegnet_tasks", []):
                continue
            k = f"{task}/{key}"
            if k not in out["epoch_vs_recording"]:
                model, search = models.make_model(specs[key], store, seed)
                out["epoch_vs_recording"][k] = leakage.epoch_vs_recording(
                    data(key, "train"), task, model, seed, search, n_boot
                )
                _write(path, out)
        for key in cfg["validation_models"]:
            k = f"{task}/{key}"
            if k not in out["validation_split"]:
                model, search = models.make_model(specs[key], store, seed)
                out["validation_split"][k] = {
                    "note": "development data",
                    **leakage.official_split(data(key, "train"), data(key, "val"), overlap_val,
                                             task, model, seed, search, n_boot),
                }  # fmt: skip
                _write(path, out)
        for key in cfg["age_models"]:
            k = f"{task}/{key}"
            if k not in out["age_increment_validation"]:
                model, search = models.make_model(specs[key], None, seed)
                out["age_increment_validation"][k] = {
                    "note": "development data",
                    **leakage.age_increment(feats["train"], feats["val"], task, model, seed,
                                            search, n_boot),
                }  # fmt: skip
                _write(path, out)
    for key in cfg["null_models"]:
        if key not in out["epoch_null"]:
            model, _ = models.make_model(specs[key], None, seed)
            out["epoch_null"][key] = permutation.epoch_null(
                feats["train"], cfg["null_task"], model, cfg["n_perm"], seed, search=False
            )
            _write(path, out)
    _write(path, out)
    return path
