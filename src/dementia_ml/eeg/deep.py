"""EEGNet on raw resting-state windows, with the same subject-level folds as the
spectral models.

Each outer fold splits participants into train and test; inside the training
participants a further 20% (by participant) is held out for early stopping. A
participant's prediction is the mean probability over their windows, so every
participant weighs once in the metrics, exactly as in ``classify.run``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from braindecode.models import EEGNet
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import GroupShuffleSplit

from dementia_ml.eeg import io
from dementia_ml.eeg.classify import TASKS
from dementia_ml.eval import bootstrap, metrics
from dementia_ml.splits import subject_folds


def make_windows(
    bids_root: Path, sfreq: float = 125.0, window_s: float = 4.0, use_derivatives: bool = True
) -> tuple[np.ndarray, pd.Series, pd.Series]:
    """Non-overlapping windows (n, channels, times), z-scored per channel per recording."""
    X, labels, subjects = [], [], []
    for row in io.participants(bids_root).itertuples():
        raw = io.load_subject(bids_root, row.subject, use_derivatives)
        raw.resample(sfreq, verbose=False)
        data = raw.get_data()
        data = (data - data.mean(axis=1, keepdims=True)) / data.std(axis=1, keepdims=True)
        n = int(window_s * sfreq)
        for k in range(data.shape[1] // n):
            X.append(data[:, k * n : (k + 1) * n])
            labels.append(row.group)
            subjects.append(row.subject)
    return np.asarray(X, dtype=np.float32), pd.Series(labels), pd.Series(subjects)


def fold_indices(subjects: pd.Series, y: pd.Series, n_splits: int = 5, seed: int = 0):
    """(train, validation, test) row indices; no participant appears in two of them."""
    out = []
    for train, test in subject_folds(
        subjects.to_numpy(), n_splits, stratify=y.to_numpy(), seed=seed
    ):
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        tr, va = next(gss.split(train, groups=subjects.iloc[train].to_numpy()))
        out.append((train[tr], train[va], test))
    return out


def _fit_predict(Xtr, ytr, Xva, yva, Xte, n_classes, seed, max_epochs, patience, batch_size, sfreq):
    torch.manual_seed(seed)
    model = EEGNet(
        n_chans=Xtr.shape[1],
        n_outputs=n_classes,
        n_times=Xtr.shape[2],
        sfreq=sfreq,
        kernel_length=int(sfreq // 2),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xva_t, yva_t = torch.from_numpy(Xva), torch.from_numpy(yva)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait, history = np.inf, None, 0, []
    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=gen)
        total = 0.0
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        history.append(total / len(perm))
        model.eval()
        with torch.no_grad():
            val = float(loss_fn(model(Xva_t), yva_t))
        if val < best - 1e-4:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(Xte)), dim=1).numpy()
    return prob, history


def run(
    X: np.ndarray,
    labels: pd.Series,
    subjects: pd.Series,
    task: str,
    seed: int = 0,
    max_epochs: int = 15,
    patience: int = 4,
    n_splits: int = 5,
    batch_size: int = 64,
    sfreq: float = 125.0,
    n_boot: int = 1000,
) -> dict:
    classes, positive = TASKS[task]
    keep = labels.isin(classes).to_numpy()
    X, lab = X[keep], labels[keep].reset_index(drop=True)
    sub = subjects[keep].reset_index(drop=True)
    y = (
        (lab == positive).astype(int)
        if positive
        else lab.map({c: i for i, c in enumerate(classes)})
    )
    y_arr = y.to_numpy().astype(np.int64)
    n_classes = len(classes) if not positive else 2
    window_prob = np.zeros((len(X), n_classes))
    first, last = [], []
    for train, val, test in fold_indices(sub, y, n_splits, seed):
        prob, hist = _fit_predict(
            X[train],
            y_arr[train],
            X[val],
            y_arr[val],
            X[test],
            n_classes,
            seed,
            max_epochs,
            patience,
            batch_size,
            sfreq,
        )
        window_prob[test] = prob
        first.append(hist[0])
        last.append(hist[-1])
    per_subject = pd.DataFrame(window_prob, index=sub).groupby(level=0).mean()
    subj_y = y.groupby(sub).first().loc[per_subject.index].to_numpy()
    prob = per_subject.iloc[:, 1].to_numpy() if positive else per_subject.to_numpy()

    def auc(i):
        if positive:
            return metrics.auc(subj_y[i], prob[i])
        from sklearn.metrics import roc_auc_score

        return float(
            roc_auc_score(subj_y[i], prob[i], multi_class="ovr", labels=range(len(classes)))
        )

    def bacc(i):
        pred = (prob[i] >= 0.5).astype(int) if positive else prob[i].argmax(axis=1)
        return metrics.balanced_accuracy(subj_y[i], pred)

    def with_ci(fn):
        est, lo, hi = bootstrap.ci(fn, n=len(subj_y), n_boot=n_boot, seed=seed)
        return {"estimate": est, "ci_low": lo, "ci_high": hi}

    preds = pd.DataFrame(
        {"prob": prob} if positive else {f"prob_{c}": prob[:, k] for k, c in enumerate(classes)},
        index=per_subject.index,
    ).assign(label=lab.groupby(sub).first().loc[per_subject.index].to_numpy())
    return {
        "task": task,
        "model": "eegnet",
        "classes": classes,
        "n_subjects": int(len(subj_y)),
        "n_windows": int(len(X)),
        "auc": with_ci(auc),
        "balanced_accuracy": with_ci(bacc),
        "train_loss_first": float(np.mean(first)),
        "train_loss_last": float(np.mean(last)),
        "subject_predictions": preds,
    }


# --- EEGNet as a scikit-learn estimator over a window store (analysis plan v2, 4) ------


class WindowStore:
    """Windows (n, channels, times) and the recording of each window. Never copied: the
    leakage arms clone estimators, and a clone must share the store, not duplicate it."""

    def __init__(self, X: np.ndarray, recording: np.ndarray):
        self.X = X
        self.recording = np.asarray(recording)

    def __deepcopy__(self, memo):
        return self


def stack(tables: list[tuple[np.ndarray, pd.DataFrame]]) -> tuple[WindowStore, list[pd.DataFrame]]:
    """One store for several window tables; each table's ``win`` re-indexed into it."""
    metas, offset = [], 0
    for X, meta in tables:
        metas.append(meta.assign(win=meta.win.to_numpy() + offset))
        offset += len(X)
    X = np.concatenate([x for x, _ in tables])
    rec = np.empty(len(X), dtype=object)
    for m in metas:
        rec[m.win.to_numpy()] = m.recording.to_numpy()
    return WindowStore(X, rec), metas


def _device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class EEGNetClassifier(ClassifierMixin, BaseEstimator):
    """EEGNet whose ``X`` is one column of window indices into ``store``. Early stopping
    on 20% of the training recordings (grouped by recording). Batches are cast to float32
    one at a time, so a float16 store is never copied whole."""

    name = "eegnet"

    def __init__(self, store=None, sfreq=100.0, seed=0, max_epochs=15, patience=4,
                 batch_size=64, device="auto"):  # fmt: skip
        self.store = store
        self.sfreq = sfreq
        self.seed = seed
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.device = device

    def _batches(self, idx, shuffle_gen=None):
        order = (
            idx[torch.randperm(len(idx), generator=shuffle_gen).numpy()]
            if shuffle_gen is not None else idx
        )  # fmt: skip
        for i in range(0, len(order), self.batch_size):
            b = order[i : i + self.batch_size]
            yield b, torch.from_numpy(np.asarray(self.store.X[b], dtype=np.float32))

    def _loss(self, idx, ymap, loss_fn, dev):
        self.model_.eval()
        total = 0.0
        with torch.no_grad():
            for b, xb in self._batches(idx):
                yb = torch.from_numpy(ymap[b])
                total += float(loss_fn(self.model_(xb.to(dev)), yb.to(dev))) * len(b)
        return total / len(idx)

    def fit(self, X, y):
        idx = np.asarray(X)[:, 0].astype(int)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        yi = np.searchsorted(self.classes_, y).astype(np.int64)
        ymap = np.zeros(len(self.store.X), dtype=np.int64)
        ymap[idx] = yi
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=self.seed)
        tr, va = next(gss.split(idx, groups=self.store.recording[idx]))
        tr, va = idx[tr], idx[va]
        dev = _device(self.device)
        torch.manual_seed(self.seed)
        n_chans, n_times = self.store.X.shape[1:]
        self.model_ = EEGNet(n_chans=n_chans, n_outputs=len(self.classes_), n_times=n_times,
                             sfreq=self.sfreq, kernel_length=int(self.sfreq // 2)).to(dev)  # fmt: skip
        opt = torch.optim.AdamW(self.model_.parameters(), lr=1e-3, weight_decay=1e-3)
        loss_fn = torch.nn.CrossEntropyLoss()
        gen = torch.Generator().manual_seed(self.seed)
        best, best_state, wait, self.history_ = np.inf, None, 0, []
        for _ in range(self.max_epochs):
            self.model_.train()
            total = 0.0
            for b, xb in self._batches(tr, gen):
                yb = torch.from_numpy(ymap[b]).to(dev)
                opt.zero_grad()
                loss = loss_fn(self.model_(xb.to(dev)), yb)
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(b)
            self.history_.append(total / len(tr))
            val = self._loss(va, ymap, loss_fn, dev)
            if val < best - 1e-4:
                best, wait = val, 0
                best_state = {k: v.detach().clone() for k, v in self.model_.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def to_cpu(self):
        """Move the fitted network to the CPU, so that scoring after a lockbox opening does
        not depend on the GPU staying available."""
        self.model_.to("cpu")
        self.device = "cpu"
        return self

    def predict_proba(self, X):
        idx = np.asarray(X)[:, 0].astype(int)
        dev = _device(self.device)
        out = []
        with torch.no_grad():
            for _, xb in self._batches(idx):
                out.append(torch.softmax(self.model_(xb.to(dev)), dim=1).cpu().numpy())
        return np.concatenate(out)
