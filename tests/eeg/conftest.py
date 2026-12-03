"""Synthetic CAUEEG-format dataset for tests (no real data is ever used in tests)."""

from __future__ import annotations

import json
from pathlib import Path

import mne
import numpy as np
import pytest

CAUEEG_CHANNELS = [
    "Fp1-AVG", "F3-AVG", "C3-AVG", "P3-AVG", "O1-AVG", "Fp2-AVG", "F4-AVG", "C4-AVG",
    "P4-AVG", "O2-AVG", "F7-AVG", "T3-AVG", "T5-AVG", "F8-AVG", "T4-AVG", "T6-AVG",
    "FZ-AVG", "CZ-AVG", "PZ-AVG", "EKG", "Photic",
]  # fmt: skip
CLASSES = ["Normal", "MCI", "Dementia"]
PHOTIC_S = (20.0, 40.0)  # photic block in every synthetic recording


def build_caueeg(
    tmp: Path,
    n_per_class: int = 4,
    sfreq: float = 200.0,
    minutes: float = 1.0,
    all_photic_serials: int = 0,
    pause_s: float = 0.0,
    seed: int = 0,
    n_test: int = 1,
) -> Path:
    """Write annotation.json, split files, event files and EDFs in the CAUEEG layout.

    Splits per class: train = n_per_class - n_test - 1, validation = 1, test = n_test. The no-overlap
    split drops the first 2 test serials (and the first validation serial).
    ``all_photic_serials`` recordings carry photic stimulation from start to end.
    ``pause_s`` > 0 mimics a paused recording: the EDF is continuous but event sample
    indices after 10 s are shifted by the pause, as in the real files.
    """
    rng = np.random.default_rng(seed)
    root = Path(tmp) / "caueeg-dataset"
    (root / "event").mkdir(parents=True)
    (root / "signal" / "edf").mkdir(parents=True)
    rows, parts = [], {"train_split": [], "validation_split": [], "test_split": []}
    n_samples = int(minutes * 60 * sfreq)
    k = 0
    for label, name in enumerate(CLASSES):
        for i in range(n_per_class):
            k += 1
            serial = f"{k:05d}"
            row = {
                "serial": serial,
                "age": int(60 + rng.integers(0, 30)),
                "symptom": [name.lower()],
            }
            rows.append(row)
            part = "train_split" if i < n_per_class - n_test - 1 else (
                "validation_split" if i == n_per_class - n_test - 1 else "test_split")  # fmt: skip
            parts[part].append({**row, "class_name": name, "class_label": label})
            whole = k <= all_photic_serials
            on, off = (
                (0, n_samples - 1)
                if whole
                else (int(PHOTIC_S[0] * sfreq), int(PHOTIC_S[1] * sfreq))
            )
            events = [
                [0, "Start Recording"],
                [1, "Eyes Closed"],
                [on, "Photic On - 5.0 Hz"],
                [off, "Photic Off"],
            ]
            if pause_s:
                p0, shift = int(10 * sfreq), int(pause_s * sfreq)
                events = [[t + shift if t > p0 else t, d] for t, d in events]
                events += [[p0, "Paused"], [p0 + shift, "Recording Resumed"]]
            (root / "event" / f"{serial}.json").write_text(json.dumps(sorted(events)))
            data = rng.normal(0, 20e-6, (len(CAUEEG_CHANNELS), n_samples))
            types = ["eeg"] * 19 + ["ecg", "misc"]
            raw = mne.io.RawArray(
                data, mne.create_info(CAUEEG_CHANNELS, sfreq, types), verbose=False
            )
            mne.export.export_raw(
                root / "signal" / "edf" / f"{serial}.edf", raw, fmt="edf", verbose=False
            )
    (root / "annotation.json").write_text(
        json.dumps(
            {"dataset_name": "CAUEEG dataset", "signal_header": CAUEEG_CHANNELS, "data": rows}
        )
    )
    header = {
        "task_name": "CAUEEG-Dementia benchmark",
        "task_description": "synthetic",
        "class_label_to_name": CLASSES,
        "class_name_to_label": {c: i for i, c in enumerate(CLASSES)},
    }
    (root / "dementia.json").write_text(json.dumps({**header, **parts}))
    no = {
        "train_split": parts["train_split"],
        "validation_split": parts["validation_split"][1:],
        "test_split": parts["test_split"][2:],
    }
    (root / "dementia-no-overlap.json").write_text(json.dumps({**header, **no}))
    return root


@pytest.fixture
def make_caueeg():
    return build_caueeg
