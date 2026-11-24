"""Per-cohort epoch feature tables on harmonised data (analysis plan, section 3).

One row per epoch with ``recording``, ``person``, ``label``, ``age`` and the spectral
features. The cache lives outside the repository (it holds per-recording data).
"""

import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from dementia_ml import paths
from dementia_ml.eeg import caueeg, features, harmonise, io

Cohort = Literal["caueeg", "ds004504", "ds006036"]
OPEN_LABELS = {"AD": "Dementia", "CN": "Normal", "FTD": "FTD"}
PARAMS = {"sfreq": 200.0, "l_freq": 1.0, "h_freq": 45.0, "epoch_s": 4.0, "overlap": 0.5,
          "ptp_uv": 500.0, "fmin": 1.0}  # fmt: skip


def default_cache() -> Path:
    return paths.data_root() / "eeg" / "cache"


def _recordings(cohort: Cohort, root: Path) -> pd.DataFrame:
    """Columns recording, person, label, age."""
    if cohort == "caueeg":
        parts = caueeg.split(root, "dementia", False).values()
        df = pd.concat(parts, ignore_index=True)
        return pd.DataFrame(
            {"recording": df.serial, "person": df.serial, "label": df.class_name, "age": df.age}
        )
    dataset = f"eeg_{cohort}"
    p = io.participants(root, dataset=dataset)
    return pd.DataFrame(
        {
            "recording": cohort + "-" + p.subject,
            "person": p.subject,
            "label": p.group.map(OPEN_LABELS),
            "age": p.age.astype(float),
        }
    )


def _load(cohort: Cohort, root: Path, rec):
    if cohort == "caueeg":
        return caueeg.load_recording(root, rec.recording)
    return io.load_subject(root, rec.person, use_derivatives=False, dataset=f"eeg_{cohort}")


def _version(cohort: Cohort, root: Path) -> str:
    if cohort == "caueeg":
        return caueeg.data_version(root)
    return hashlib.sha256((Path(root) / "participants.tsv").read_bytes()).hexdigest()[:12]


def feature_table(
    cohort: Cohort,
    cache: Path | None = None,
    root: Path | None = None,
    max_epochs: int = 60,
    seed: int = 0,
) -> pd.DataFrame:
    if root is None:
        root = caueeg.root() if cohort == "caueeg" else paths.data_root() / "eeg" / cohort
    cache = Path(cache or default_cache())
    key = {"cohort": cohort, "version": _version(cohort, root), "max_epochs": max_epochs,
           "seed": seed, **PARAMS}  # fmt: skip
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]
    path = cache / f"features_{cohort}_{digest}.parquet"
    if path.exists():
        out = pd.read_parquet(path)
        out.attrs["n_dropped"] = int(json.loads(path.with_suffix(".json").read_text())["n_dropped"])
        return out

    rng = np.random.default_rng(seed)
    parts, dropped = [], 0
    for rec in _recordings(cohort, root).itertuples(index=False):
        raw = harmonise.harmonise(
            _load(cohort, root, rec), PARAMS["sfreq"], PARAMS["l_freq"], PARAMS["h_freq"]
        )
        epochs = harmonise.clean_epochs(raw, PARAMS["epoch_s"], PARAMS["overlap"], PARAMS["ptp_uv"])
        if len(epochs) == 0:
            dropped += 1
            continue
        if len(epochs) > max_epochs:
            epochs = epochs[np.sort(rng.choice(len(epochs), max_epochs, replace=False))]
        f = features.epochs_features(epochs, fmin=PARAMS["fmin"])
        parts.append(
            f.assign(recording=rec.recording, person=rec.person, label=rec.label, age=rec.age)
        )
    out = pd.concat(parts, ignore_index=True)
    cache.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    path.with_suffix(".json").write_text(json.dumps({**key, "n_dropped": dropped}))
    out.attrs["n_dropped"] = dropped
    return out
