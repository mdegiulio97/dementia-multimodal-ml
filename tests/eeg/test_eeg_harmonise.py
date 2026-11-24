import mne
import pytest

from dementia_ml.eeg import caueeg, harmonise


@pytest.fixture
def caueeg_raw(tmp_path, make_caueeg):
    root = make_caueeg(tmp_path, n_per_class=3)
    return mne.io.read_raw_edf(caueeg.edf_path(root, "00001"), preload=True, verbose=False)


def test_harmonise_renames_and_picks(caueeg_raw):
    out = harmonise.harmonise(caueeg_raw)
    assert tuple(out.ch_names) == harmonise.CH19 and out.info["sfreq"] == 200.0


def test_harmonise_missing_channel_names_it(caueeg_raw):
    with pytest.raises(ValueError, match="Pz"):
        harmonise.harmonise(caueeg_raw.copy().drop_channels(["PZ-AVG"]))


def test_photic_segments_excluded(tmp_path, make_caueeg):
    root = make_caueeg(tmp_path, n_per_class=3)
    raw = caueeg.load_recording(root, "00001")
    ep = harmonise.clean_epochs(harmonise.harmonise(raw))
    assert 0 < len(ep) < raw.times[-1] / 2


def test_kept_segments_eyes_closed_without_photic():
    import pandas as pd

    ev = pd.DataFrame(
        {
            "onset_s": [0.0, 5.0, 20.0, 40.0, 50.0],
            "description": [
                "Start Recording",
                "Eyes Closed",
                "Photic On - 5.0 Hz",
                "Photic Off",
                "Eyes Open",
            ],
        }
    )
    assert caueeg.kept_segments(ev, 60.0) == [(5.0, 20.0), (40.0, 50.0)]
