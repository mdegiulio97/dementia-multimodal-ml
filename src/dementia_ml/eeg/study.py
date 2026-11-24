"""CAUEEG leakage study (analysis plan in docs/analysis_plan_eeg_leakage.md).

``development`` uses only the CAUEEG training and validation splits and never opens a
locked set. Results are aggregates only; the JSON is rewritten after every comparison so
that a long run leaves partial results.
"""

import json
from pathlib import Path

from dementia_ml import paths, provenance
from dementia_ml.eeg import caueeg, cohorts, leakage


def _write(path: Path, out: dict) -> None:
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False))


def development(
    cfg: dict, root: Path | None = None, cache: Path | None = None, out_root: Path | None = None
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
    for task in cfg["tasks"]:
        out["age_only_cv"][task] = leakage.age_only(train, None, task, seed, n_boot)
        for model in cfg["models"]:
            key = f"{task}/{model}"
            out["epoch_vs_recording"][key] = leakage.epoch_vs_recording(
                train, task, model, seed, cfg["search"], n_boot
            )
            _write(path, out)
            out["validation_split"][key] = {
                "note": "development data",
                **leakage.official_split(
                    train, val, overlap_val, task, model, seed, cfg["search"], n_boot
                ),
            }
            out["selection_outside"][key] = leakage.selection_outside(
                train, task, model, seed, n_boot
            )
            _write(path, out)
            if cfg.get("fixed_sensitivity"):
                out["fixed_sensitivity"][key] = leakage.epoch_vs_recording(
                    train, task, model, seed, False, n_boot
                )
                _write(path, out)
    _write(path, out)
    return path
