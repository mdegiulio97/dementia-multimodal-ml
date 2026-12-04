import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("braindecode")

from dementia_ml.eeg import deep  # noqa: E402


def _windows(n_per_group=12, per_subject=8, n_ch=4, sfreq=125, seconds=2, seed=0):
    """Two groups that differ in 10 Hz amplitude; one row of windows per subject."""
    rng = np.random.default_rng(seed)
    t = np.arange(sfreq * seconds) / sfreq
    X, labels, subjects = [], [], []
    for group in ["CN", "AD"]:
        for s in range(n_per_group):
            amp = 2.0 if group == "CN" else 0.5
            for _ in range(per_subject):
                x = amp * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6)) + rng.normal(
                    0, 1, (n_ch, len(t))
                )
                X.append(x)
                labels.append(group)
                subjects.append(f"{group}{s}")
    return np.asarray(X, dtype=np.float32), pd.Series(labels), pd.Series(subjects)


def test_eegnet_windows_never_cross_subjects():
    _, y, s = _windows()
    for train, val, test in deep.fold_indices(s, y, n_splits=3, seed=0):
        groups = [set(s.iloc[i]) for i in (train, val, test)]
        assert not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]
        assert groups[1], "inner validation set must not be empty"


def test_eegnet_learns_synthetic_alpha_difference():
    X, y, s = _windows()
    res = deep.run(X, y, s, task="AD_vs_CN", seed=0, max_epochs=4, n_splits=3, sfreq=125)
    assert {"auc", "balanced_accuracy", "subject_predictions", "n_subjects", "classes"} <= set(res)
    assert res["n_subjects"] == 24 and len(res["subject_predictions"]) == 24
    assert res["train_loss_first"] > res["train_loss_last"]


def _window_tables(n_rec=12, per_rec=6, n_times=200, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_times) / 100.0
    X, rows = [], []
    for r in range(n_rec):
        label = "Dementia" if r % 2 else "Normal"
        amp = 0.5 if r % 2 else 2.0
        for _ in range(per_rec):
            X.append(amp * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6))
                     + rng.normal(0, 1, (19, n_times)))  # fmt: skip
            rows.append({"recording": f"w{seed}_{r:03d}", "person": f"w{seed}_{r:03d}",
                         "label": label, "age": 70.0, "win": len(rows)})  # fmt: skip
    return np.asarray(X, dtype=np.float32), pd.DataFrame(rows)


def test_store_not_copied_by_clone():
    from sklearn.base import clone

    X, meta = _window_tables()
    store = deep.WindowStore(X, meta.recording.to_numpy())
    assert clone(deep.EEGNetClassifier(store)).store is store


def test_stack_reindexes_windows():
    a, b = _window_tables(seed=0), _window_tables(seed=1)
    store, (ma, mb) = deep.stack([a, b])
    assert store.X.shape[0] == len(ma) + len(mb)
    assert mb.win.min() == len(ma)
    assert list(store.recording[mb.win.to_numpy()]) == list(mb.recording)


def test_eegnet_runs_in_official_split():
    from dementia_ml.eeg import leakage

    store, (tr, te) = deep.stack([_window_tables(seed=0), _window_tables(seed=1)])
    est = deep.EEGNetClassifier(store, max_epochs=2, patience=2, batch_size=16)
    out = leakage.official_split(tr, te, {te.recording.iloc[0]}, "Dementia_vs_Normal", est,
                                 n_boot=20)  # fmt: skip
    assert out["model"] == "eegnet" and 0 <= out["all"]["auc"]["estimate"] <= 1


def test_eegnet_receives_no_age():
    from dementia_ml.eeg import leakage

    _, meta = _window_tables()
    with pytest.raises(ValueError, match="EEGNet receives no age"):
        leakage._X(meta, age=True)


def test_eegnet_to_cpu_still_predicts():
    store, (tr, te) = deep.stack([_window_tables(seed=0), _window_tables(seed=1)])
    est = deep.EEGNetClassifier(store, max_epochs=1, patience=1, batch_size=16)
    est.fit(tr[["win"]].to_numpy(), tr.label.to_numpy())
    est.to_cpu()
    assert est.device == "cpu"
    assert next(est.model_.parameters()).device.type == "cpu"
    assert est.predict_proba(te[["win"]].to_numpy()).shape == (len(te), 2)
