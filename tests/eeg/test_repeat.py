import json

import numpy as np
import pandas as pd

from dementia_ml.eeg import repeat


def _pair(n=40, n_ep=12, dims=20, shift=0.5, seed=0):
    """Two tables of the same people: random labels, a strong person fingerprint and a
    condition shift between the two recordings."""
    rng = np.random.default_rng(seed)
    labels = rng.permutation(["Dementia", "Normal"] * (n // 2))
    tables = []
    offsets = rng.normal(0, 1, (n, dims))
    for cond in (0.0, shift):
        rows = []
        for p in range(n):
            for _ in range(n_ep):
                f = offsets[p] + cond + rng.normal(0, 0.3, dims)
                rows.append({"recording": f"r{cond}_{p:03d}", "person": f"{p:03d}",
                             "label": labels[p], "age": 65.0,
                             **{f"x{i}": v for i, v in enumerate(f)}})  # fmt: skip
        tables.append(pd.DataFrame(rows))
    return tables


def test_seen_people_inflate_auc_without_label_signal():
    a, b = _pair()
    out = repeat.known_identity(a, b, model="lgbm", search=False, n_boot=200)
    assert out["auc"]["inflation"]["ci_low"] > 0.2
    assert 0.25 < out["auc"]["unseen"]["estimate"] < 0.75
    assert out["n_persons"] == 40 and {"seen", "unseen", "inflation"} <= out["auc"].keys()
    assert "001" not in json.dumps(out)


def test_reference_on_first_cohort_is_reported():
    a, b = _pair()
    out = repeat.known_identity(a, b, model="logreg", search=False, n_boot=50)
    assert {"estimate", "ci_low", "ci_high"} <= out["internal_unseen_auc"].keys()


def test_pairing_check_finds_true_partners_and_rejects_shuffled():
    a, b = _pair()
    good = repeat.pairing_check(a, b)
    assert good["top1"] > 0.9 and good["mean_rank"] < 1.5 and good["n"] == 40
    perm = dict(zip(sorted(b.person.unique()), np.random.default_rng(1).permutation(
        sorted(b.person.unique())), strict=True))  # fmt: skip
    bad = repeat.pairing_check(a, b.assign(person=b.person.map(perm)))
    assert bad["top1"] < 0.2


def test_run_writes_open_result_with_provenance(tmp_path):
    a, b = _pair()
    cfg = {"task": "Dementia_vs_Normal", "models": ["logreg"], "search": False,
           "n_boot": 20, "seed": 0}  # fmt: skip
    path = repeat.run(cfg, a, b, out_root=tmp_path)
    res = json.loads(path.read_text())
    assert path.name == "eeg_repeat_ds006036.json" and path.parent.name == "open"
    assert {"pairing_check", "known_identity", "provenance"} <= res.keys()
    assert "logreg" in res["known_identity"]


def test_run_v2_writes_identity_and_null(tmp_path):
    a, b = _pair(n=20)
    cfg = {"task": "Dementia_vs_Normal", "n_boot": 20, "seed": 0, "n_perm": 2,
           "models": {"knn": {"name": "knn"}, "lgbm_fixed": {"name": "lgbm", "search": False}},
           "identity_models": ["knn", "lgbm_fixed"], "null_models": ["knn"]}  # fmt: skip
    path = repeat.run_v2(cfg, a, b, out_root=tmp_path)
    res = json.loads(path.read_text())
    assert path.name == "eeg_repeat_v2.json" and path.parent.name == "open"
    assert set(res["known_identity"]) == {"knn", "lgbm_fixed"}
    assert res["known_identity_null"]["knn"]["n_perm"] == 2
    assert "provenance" in res
