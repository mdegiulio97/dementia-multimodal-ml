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


def _key(cohort: Cohort, root: Path, max_epochs: int, seed: int) -> dict:
    return {"cohort": cohort, "version": _version(cohort, root), "max_epochs": max_epochs,
            "seed": seed, **PARAMS}  # fmt: skip


def _digest(key: dict) -> str:
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]


def _iter_epochs(cohort: Cohort, root: Path, max_epochs: int, seed: int):
    """(recording row, harmonised clean epochs or None), with the seeded choice of at most
    ``max_epochs`` epochs; shared by the feature and the window tables."""
    rng = np.random.default_rng(seed)
    for rec in _recordings(cohort, root).itertuples(index=False):
        raw = harmonise.harmonise(
            _load(cohort, root, rec), PARAMS["sfreq"], PARAMS["l_freq"], PARAMS["h_freq"]
        )
        epochs = harmonise.clean_epochs(raw, PARAMS["epoch_s"], PARAMS["overlap"], PARAMS["ptp_uv"])
        if len(epochs) == 0:
            yield rec, None
            continue
        if len(epochs) > max_epochs:
            epochs = epochs[np.sort(rng.choice(len(epochs), max_epochs, replace=False))]
        yield rec, epochs


def _default_root(cohort: Cohort, root: Path | None) -> Path:
    if root is not None:
        return Path(root)
    return caueeg.root() if cohort == "caueeg" else paths.data_root() / "eeg" / cohort


def feature_table(
    cohort: Cohort,
    cache: Path | None = None,
    root: Path | None = None,
    max_epochs: int = 60,
    seed: int = 0,
) -> pd.DataFrame:
    root = _default_root(cohort, root)
    cache = Path(cache or default_cache())
    key = _key(cohort, root, max_epochs, seed)
    path = cache / f"features_{cohort}_{_digest(key)}.parquet"
    if path.exists():
        out = pd.read_parquet(path)
        out.attrs["n_dropped"] = int(json.loads(path.with_suffix(".json").read_text())["n_dropped"])
        return out

    parts, dropped = [], 0
    for rec, epochs in _iter_epochs(cohort, root, max_epochs, seed):
        if epochs is None:
            dropped += 1
            continue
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


def window_table(
    cohort: Cohort,
    cache: Path | None = None,
    root: Path | None = None,
    max_epochs: int = 60,
    seed: int = 0,
    sfreq: float = 100.0,
) -> tuple[np.ndarray, pd.DataFrame]:
    """The epochs of ``feature_table`` as raw windows for EEGNet (analysis plan v2, 4):
    resampled to ``sfreq``, z-scored per channel per recording over its kept epochs.
    Returns X (n, 19, times) float32 and meta (recording, person, label, age, win)."""
    root = _default_root(cohort, root)
    cache = Path(cache or default_cache())
    key = {**_key(cohort, root, max_epochs, seed), "windows_sfreq": sfreq}
    path = cache / f"windows_{cohort}_{_digest(key)}.npz"
    meta_path = path.with_suffix(".parquet")
    if path.exists() and meta_path.exists():
        return np.load(path)["X"].astype(np.float32), pd.read_parquet(meta_path)

    xs, rows = [], []
    for rec, epochs in _iter_epochs(cohort, root, max_epochs, seed):
        if epochs is None:
            continue
        data = epochs.copy().resample(sfreq, verbose=False).get_data()
        sd = data.std(axis=(0, 2), keepdims=True)
        data = (data - data.mean(axis=(0, 2), keepdims=True)) / np.where(sd > 0, sd, 1.0)
        xs.append(data.astype(np.float32))
        rows += [{"recording": rec.recording, "person": rec.person, "label": rec.label,
                  "age": rec.age}] * len(data)  # fmt: skip
    X = np.concatenate(xs).astype(np.float16)  # stored as float16; every run sees the same
    meta = pd.DataFrame(rows).assign(win=np.arange(len(X)))
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(path, X=X)
    meta.to_parquet(meta_path)
    return X.astype(np.float32), meta
