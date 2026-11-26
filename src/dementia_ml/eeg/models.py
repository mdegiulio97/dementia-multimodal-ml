"""Model specs from the configs of analysis plan v2: ``{name, search, params}``.

Spectral models are passed to the leakage arms by name; EEGNet as an estimator over a
window store (it needs the windows, so it is built here).
"""


def make_model(spec: dict, store=None, seed: int = 0):
    """(model, search) for the leakage arms."""
    if spec["name"] == "eegnet":
        from dementia_ml.eeg import deep

        return deep.EEGNetClassifier(store, seed=seed, **spec.get("params", {})), False
    return spec["name"], bool(spec.get("search", False)) and spec["name"] != "knn"
