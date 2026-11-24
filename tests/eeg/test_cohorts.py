from dementia_ml.eeg import caueeg, cohorts


def test_recording_without_epochs_is_counted(tmp_path, make_caueeg):
    root = make_caueeg(tmp_path, n_per_class=3, all_photic_serials=1)
    df = cohorts.feature_table("caueeg", tmp_path / "cache", root=root)
    n_task = sum(len(p) for p in caueeg.split(root, "dementia", False).values())
    assert df.attrs["n_dropped"] == 1 and df.recording.nunique() == n_task - 1
    assert {"recording", "person", "label", "age", "peak_alpha_hz"} <= set(df.columns)
    assert set(df.label) <= {"Normal", "MCI", "Dementia"}


def test_epoch_cap_and_cache(tmp_path, make_caueeg):
    root = make_caueeg(tmp_path, n_per_class=3)
    a = cohorts.feature_table("caueeg", tmp_path / "cache", root=root, max_epochs=5)
    assert a.groupby("recording").size().max() == 5
    b = cohorts.feature_table("caueeg", tmp_path / "cache", root=root, max_epochs=5)
    assert a.equals(b) and len(list((tmp_path / "cache").glob("*.parquet"))) == 1
