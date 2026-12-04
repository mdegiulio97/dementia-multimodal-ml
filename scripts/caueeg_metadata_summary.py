"""Aggregate summary of CAUEEG metadata (no signal samples are read).

    uv run python scripts/caueeg_metadata_summary.py

Reads annotation.json, the dementia split files, the event files and the EDF headers.
Writes results/caueeg/metadata_summary_aggregate.json: counts, quantiles and the event
vocabulary. Event descriptions seen in fewer than MIN_RECORDINGS recordings are only
counted (they may be free-text notes). No serial appears in the output.
"""

import json
import re
from collections import Counter

import mne
import numpy as np

from dementia_ml import paths, provenance
from dementia_ml.eeg import caueeg

MIN_RECORDINGS = 5


def _q(x) -> dict:
    x = np.asarray(x, dtype=float)
    return {
        "n": int(len(x)),
        "median": float(np.median(x)),
        "q1": float(np.quantile(x, 0.25)),
        "q3": float(np.quantile(x, 0.75)),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def normalise(desc: str) -> str:
    """Collapse numbers so that 'Photic On - 3.0 Hz' and '... 5.0 Hz' share one entry."""
    return re.sub(r"\d+(\.\d+)?", "#", desc.strip())


def eyes_closed_clean_s(ev, dur: float) -> float:
    """Seconds with eyes closed, outside photic stimulation and hyperventilation.

    State machine over events: 'Eyes Closed' / 'Eyes Open' toggle the eye state;
    'Photic On' ... 'Photic Off' and 'HV ... On' ... 'HV - Off' are excluded;
    'Paused' ends a segment (time after the last event up to the EDF end counts
    only if the eyes are closed and nothing is excluded).
    """
    closed = photic = hv = False
    t_prev, total = 0.0, 0.0
    for t, d in zip(list(ev.onset_s) + [dur], list(ev.description) + ["__end__"], strict=True):
        t = min(max(t, 0.0), dur)
        if closed and not photic and not hv:
            total += max(0.0, t - t_prev)
        t_prev = t
        if d == "Eyes Closed":
            closed = True
        elif d == "Eyes Open":
            closed = False
        elif d.startswith("Photic On"):
            photic = True
        elif d == "Photic Off":
            photic = False
        elif d.startswith("HV") and d.rstrip().endswith("On"):
            hv = True
        elif d == "HV - Off":
            hv = False
        elif d == "Paused":
            closed = False
    return total


def main() -> None:
    root = caueeg.root()
    ann = caueeg.annotations(root)
    std, no = caueeg.split(root, "dementia", False), caueeg.split(root, "dementia", True)
    out: dict = {"n_recordings": int(len(ann))}
    out["dementia_task"] = {
        name: {p: s[p].class_name.value_counts().to_dict() for p in caueeg.PARTS}
        for name, s in (("standard", std), ("no_overlap", no))
    }
    out["overlap"] = {p: len(caueeg.overlap_serials(root, p)) for p in ("validation", "test")}
    task = ann.merge(
        std["train"]
        .assign(part="train")
        ._append([std["validation"].assign(part="validation"), std["test"].assign(part="test")])[
            ["serial", "class_name"]
        ],
        on="serial",
    )
    out["age_by_class"] = {c: _q(g.age) for c, g in task.groupby("class_name")}

    vocab: Counter = Counter()
    onset_beyond_end = 0
    durations, n_events, usable = [], [], []
    for serial in ann.serial:
        ev = caueeg.events(root, serial)
        raw = mne.io.read_raw_edf(caueeg.edf_path(root, serial), preload=False, verbose=False)
        dur = raw.n_times / raw.info["sfreq"]
        durations.append(dur / 60)
        n_events.append(len(ev))
        onset_beyond_end += int(ev.onset_s.max() > dur + 1) if len(ev) else 0
        vocab.update(set(ev.description.map(normalise)))
        usable.append(eyes_closed_clean_s(ev, dur) / 60)
    common = {d: n for d, n in vocab.most_common() if n >= MIN_RECORDINGS}
    out["edf_duration_min"] = _q(durations)
    out["events_per_recording"] = _q(n_events)
    out["recordings_with_event_onset_after_end"] = onset_beyond_end
    u = np.asarray(usable)
    out["eyes_closed_clean_min"] = _q(u)
    out["recordings_with_eyes_closed_clean"] = {
        f">={m}min": int((u >= m).sum()) for m in (0.5, 1, 2, 3, 5)
    }
    out["event_vocabulary_min5"] = common
    out["event_vocabulary_rare"] = {
        "n_distinct": int(sum(1 for n in vocab.values() if n < MIN_RECORDINGS)),
        "n_occurrences": int(sum(n for n in vocab.values() if n < MIN_RECORDINGS)),
    }
    out["provenance"] = provenance.block(
        "caueeg", caueeg.data_version(root), {"script": "scripts/caueeg_metadata_summary.py"}, 0
    )
    path = paths.results_dir("caueeg") / "metadata_summary_aggregate.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(path)


if __name__ == "__main__":
    main()
