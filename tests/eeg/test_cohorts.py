import numpy as np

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


def test_window_table_matches_feature_table(tmp_path, make_caueeg):
    root = make_caueeg(tmp_path, n_per_class=3, all_photic_serials=1)
    feats = cohorts.feature_table("caueeg", tmp_path / "cache", root=root, max_epochs=5)
    X, meta = cohorts.window_table("caueeg", tmp_path / "cache", root=root, max_epochs=5)
    cols = ["recording", "person", "label", "age"]
    assert meta[cols].reset_index(drop=True).equals(feats[cols].reset_index(drop=True))
    assert X.shape == (len(meta), 19, 400) and X.dtype.name == "float32"
    assert list(meta.win) == list(range(len(meta)))
    X2, meta2 = cohorts.window_table("caueeg", tmp_path / "cache", root=root, max_epochs=5)
    assert meta2.equals(meta) and np.allclose(X2, X)


def test_feature_cache_digest_unchanged(tmp_path, make_caueeg):
    import hashlib
    import json

    root = make_caueeg(tmp_path, n_per_class=3)
    cohorts.feature_table("caueeg", tmp_path / "cache", root=root, max_epochs=5, seed=0)
    key = {"cohort": "caueeg", "version": caueeg.data_version(root), "max_epochs": 5,
           "seed": 0, **cohorts.PARAMS}  # fmt: skip
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]
    assert (tmp_path / "cache" / f"features_caueeg_{digest}.parquet").exists()


def test_window_zscore(tmp_path, make_caueeg):
    root = make_caueeg(tmp_path, n_per_class=3)
    X, meta = cohorts.window_table("caueeg", tmp_path / "cache", root=root, max_epochs=5)
    for _, rows in meta.groupby("recording").win:
        x = X[rows.to_numpy()]
        np.testing.assert_allclose(x.mean(axis=(0, 2)), 0, atol=1e-2)
        np.testing.assert_allclose(x.std(axis=(0, 2)), 1, atol=1e-2)
