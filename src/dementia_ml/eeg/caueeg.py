"""Read the CAUEEG dataset (Kim, Youn & Paik 2023, NeuroImage, doi:10.1016/j.neuroimage.2023.120054).

CAUEEG is distributed under a data-use agreement: it lives outside the repository
(env ``CAUEEG_ROOT``) and only aggregates of it may be written to tracked files.
There are no person identifiers; the official "no-overlap" splits are the only
information on which recordings share a person.
"""

import json
import os
from pathlib import Path
from typing import Literal

import pandas as pd

DEFAULT_ROOT = Path.home() / "data" / "eeg-leakage" / "caueeg" / "caueeg-dataset" / "caueeg-dataset"
SFREQ = 200.0  # Hz; event onsets are sample indices at this rate
PARTS = ("train", "validation", "test")


def root() -> Path:
    return Path(os.environ.get("CAUEEG_ROOT", DEFAULT_ROOT))


def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def annotations(root: Path) -> pd.DataFrame:
    data = _json(Path(root) / "annotation.json")["data"]
    return pd.DataFrame(
        {
            "serial": [r["serial"] for r in data],
            "age": [float(r["age"]) for r in data],
            "symptoms": [list(r["symptom"]) for r in data],
        }
    )


def split(
    root: Path, task: Literal["dementia", "abnormal"] = "dementia", no_overlap: bool = False
) -> dict[str, pd.DataFrame]:
    name = f"{task}-no-overlap.json" if no_overlap else f"{task}.json"
    s = _json(Path(root) / name)
    cols = ["serial", "age", "class_name", "class_label"]
    return {p: pd.DataFrame(s[f"{p}_split"])[cols] for p in PARTS}


def overlap_serials(root: Path, part: Literal["validation", "test"]) -> set[str]:
    """Recordings of the standard split whose person also appears in training."""
    std = split(root, "dementia", False)[part]
    no = split(root, "dementia", True)[part]
    return set(std.serial) - set(no.serial)


def events(root: Path, serial: str) -> pd.DataFrame:
    """Events on the EDF clock.

    Event sample indices count the time a recording was paused, but the EDF does not
    contain the paused intervals (checked on the real files: the excess of the last
    onset over the EDF length equals the summed "Paused" -> "Recording Resumed" gaps).
    Onsets after a pause are shifted back by the cumulative pause length.
    """
    ev = _json(Path(root) / "event" / f"{serial}.json")
    onsets, descs, paused_total, paused_at = [], [], 0.0, None
    for sample, desc in ev:
        t, desc = sample / SFREQ, str(desc)
        if desc == "Recording Resumed" and paused_at is not None:
            paused_total += t - paused_at
            paused_at = None
        onsets.append(t - paused_total)
        descs.append(desc)
        if desc == "Paused":
            paused_at = t
    return pd.DataFrame({"onset_s": onsets, "description": descs})


def edf_path(root: Path, serial: str) -> Path:
    return Path(root) / "signal" / "edf" / f"{serial}.edf"


def data_version(root: Path) -> str:
    import hashlib

    digest = hashlib.sha256((Path(root) / "annotation.json").read_bytes()).hexdigest()
    return f"annotation.json sha256:{digest[:12]}"
