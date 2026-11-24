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


def kept_segments(ev: pd.DataFrame, duration_s: float) -> list[tuple[float, float]]:
    """Eyes-closed time outside photic stimulation and hyperventilation (analysis plan 3).

    'Eyes Closed' opens and 'Eyes Open' or 'Paused' closes the eyes-closed state;
    'Photic On' ... 'Photic Off' and 'HV ... On' ... 'HV - Off' are excluded.
    """
    closed = photic = hv = False
    segments: list[tuple[float, float]] = []
    t_prev = 0.0
    times = [*ev.onset_s, duration_s]
    descs = [*ev.description, "__end__"]
    for t, d in zip(times, descs, strict=True):
        t = min(max(float(t), 0.0), duration_s)
        if closed and not photic and not hv and t > t_prev:
            if segments and segments[-1][1] == t_prev:
                segments[-1] = (segments[-1][0], t)
            else:
                segments.append((t_prev, t))
        t_prev = t
        if d == "Eyes Closed":
            closed = True
        elif d in ("Eyes Open", "Paused"):
            closed = False
        elif d.startswith("Photic On"):
            photic = True
        elif d == "Photic Off":
            photic = False
        elif d.startswith("HV") and d.rstrip().endswith("On"):
            hv = True
        elif d == "HV - Off":
            hv = False
    return segments


def load_recording(root: Path, serial: str):
    """EDF with everything outside ``kept_segments`` annotated ``BAD_excluded``."""
    import mne

    raw = mne.io.read_raw_edf(edf_path(root, serial), preload=False, verbose=False)
    duration = raw.n_times / raw.info["sfreq"]
    keep = kept_segments(events(root, serial), duration)
    onsets, durations, t = [], [], 0.0
    for start, end in [*keep, (duration, duration)]:
        if start > t:
            onsets.append(t)
            durations.append(start - t)
        t = end
    raw.set_annotations(mne.Annotations(onsets, durations, ["BAD_excluded"] * len(onsets)))
    return raw
