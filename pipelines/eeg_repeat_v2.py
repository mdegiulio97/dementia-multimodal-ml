"""Analysis plan v2 on ds004504 -> ds006036: known identity for the added models and the
person-level label permutation (H2).

    uv run --extra dl python pipelines/eeg_repeat_v2.py

Needs the raw recordings of both OpenNeuro datasets under DEMENTIA_ML_DATA/eeg/ and the tag
eeg-leakage-plan-v2. Writes results/open/eeg_repeat_v2.json (aggregates only).
"""

import subprocess
import sys

import yaml

from dementia_ml import paths
from dementia_ml.eeg import cohorts, lockbox, repeat

if __name__ == "__main__":
    tags = subprocess.run(["git", "tag", "-l", lockbox.PLAN_TAG], cwd=paths.REPO_ROOT,
                          capture_output=True, text=True, check=True).stdout.split()  # fmt: skip
    if lockbox.PLAN_TAG not in tags:
        sys.exit(f"tag {lockbox.PLAN_TAG} is missing: analysis plan v2 is not frozen yet")
    with open("configs/eeg_repeat_v2.yaml") as fh:
        cfg = yaml.safe_load(fh)
    a, b = cohorts.feature_table("ds004504"), cohorts.feature_table("ds006036")
    windows = None
    if any(cfg["models"][k]["name"] == "eegnet" for k in cfg["identity_models"]):
        windows = (cohorts.window_table("ds004504"), cohorts.window_table("ds006036"))
    root = paths.data_root() / "eeg"
    version = "+".join(cohorts._version(c, root / c) for c in ("ds004504", "ds006036"))
    print(repeat.run_v2(cfg, a, b, windows=windows, data_version=version))
