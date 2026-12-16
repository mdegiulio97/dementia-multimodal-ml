"""Post hoc (not in plan v2): does EEG add to age once the features are age-residualised?

    uv run python pipelines/eeg_caueeg_posthoc_age.py

Development data only: fitted on the CAUEEG training split, scored on the new persons of the
validation split. The locked test split is not opened. Each spectral feature is regressed on
age in the training Normal recordings (epoch level, ordinary least squares) and replaced by its
residual in training and validation, so that the normal-ageing trend is removed. The script
then runs the same age-only / EEG / EEG-plus-age comparison as plan v2 (H-age) on raw and on
residualised features. Writes results/caueeg/posthoc_age_residual_dev_aggregate.json (aggregates only).
"""

import json

import numpy as np

from dementia_ml import paths
from dementia_ml.eeg import caueeg, cohorts, leakage

TASKS = ["MCI_vs_Normal", "Dementia_vs_Normal", "3class"]
MODELS = [("logreg", True), ("lgbm", False), ("knn", False)]


def residualise(train, val):
    feat = [c for c in train.columns if c not in leakage.META]
    ref = train[train.label == "Normal"]
    A = np.column_stack([np.ones(len(ref)), ref.age.to_numpy(float)])
    coef, *_ = np.linalg.lstsq(A, ref[feat].to_numpy(float), rcond=None)
    out = []
    for d in (train, val):
        d = d.copy()
        B = np.column_stack([np.ones(len(d)), d.age.to_numpy(float)])
        d[feat] = d[feat].to_numpy(float) - B @ coef
        out.append(d)
    return out


def main():
    root = caueeg.root()
    df = cohorts.feature_table("caueeg", root=root, max_epochs=60, seed=0)
    std = caueeg.split(root, "dementia", False)
    train = df[df.recording.isin(set(std["train"].serial))]
    val = df[df.recording.isin(set(std["validation"].serial))]
    overlap = set(caueeg.overlap_serials(root, "validation"))
    rtrain, rval = residualise(train, val)
    out = {
        "status": "post hoc, development data (training -> validation new persons)",
        "residualisation": "OLS on age, training Normal epochs",
        "results": [],
    }
    for task in TASKS:
        for model, search in MODELS:
            for arm, (tr, va) in (("raw", (train, val)), ("age_residualised", (rtrain, rval))):
                r = leakage.age_increment(
                    tr, va, task, model, seed=0, search=search, n_boot=1000, exclude=overlap
                )
                r["features"] = arm
                out["results"].append(r)
                e = r.get("eeg", {}).get("auc", {}).get("estimate")
                print(task, model, arm, e, flush=True)
    path = paths.results_dir("caueeg") / "posthoc_age_residual_dev_aggregate.json"
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
