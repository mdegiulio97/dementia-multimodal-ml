"""One preprocessing for every cohort (analysis plan, section 3)."""

import mne

CH19: tuple[str, ...] = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
    "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2",
)  # fmt: skip
_CANON = {c.lower(): c for c in CH19}


def _canonical(name: str) -> str | None:
    base = name.removesuffix("-AVG").removeprefix("EEG ").strip()
    return _CANON.get(base.lower())


def harmonise(
    raw: mne.io.BaseRaw, sfreq: float = 200.0, l_freq: float = 1.0, h_freq: float = 45.0
) -> mne.io.BaseRaw:
    """Rename to CH19, keep only CH19, average reference, band-pass, resample."""
    raw = raw.copy().load_data()
    mapping = {ch: c for ch in raw.ch_names if (c := _canonical(ch))}
    missing = [c for c in CH19 if c not in mapping.values()]
    if missing:
        raise ValueError(f"missing channels: {', '.join(missing)}")
    raw.rename_channels(mapping)
    raw.pick(list(CH19))
    raw.set_channel_types(dict.fromkeys(CH19, "eeg"))
    raw.set_eeg_reference("average", verbose=False)
    raw.filter(l_freq, h_freq, verbose=False)
    if raw.info["sfreq"] != sfreq:
        raw.resample(sfreq, verbose=False)
    return raw


def clean_epochs(
    raw: mne.io.BaseRaw, epoch_s: float = 4.0, overlap: float = 0.5, ptp_uv: float = 500.0
) -> mne.Epochs:
    """Fixed-length epochs outside BAD annotations, minus epochs over ``ptp_uv`` peak to peak."""
    epochs = mne.make_fixed_length_epochs(
        raw,
        duration=epoch_s,
        overlap=epoch_s * overlap,
        reject_by_annotation=True,
        preload=True,
        verbose=False,
    )
    if len(epochs):
        epochs.drop_bad(reject={"eeg": ptp_uv * 1e-6}, verbose=False)
    return epochs
