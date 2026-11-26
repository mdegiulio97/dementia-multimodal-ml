"""CAUEEG development runs of analysis plan v2 (no locked test set is opened).

    uv run --extra dl python pipelines/eeg_caueeg_dev_v2.py [--resume]

Needs CAUEEG under CAUEEG_ROOT (data-use agreement; never in the repository) and the tag
eeg-leakage-plan-v2. Writes results/caueeg/leakage_dev_v2_aggregate.json (aggregates only).
"""

import subprocess
import sys

import yaml

from dementia_ml import paths
from dementia_ml.eeg import lockbox, study

if __name__ == "__main__":
    tags = subprocess.run(["git", "tag", "-l", lockbox.PLAN_TAG], cwd=paths.REPO_ROOT,
                          capture_output=True, text=True, check=True).stdout.split()  # fmt: skip
    if lockbox.PLAN_TAG not in tags:
        sys.exit(f"tag {lockbox.PLAN_TAG} is missing: analysis plan v2 is not frozen yet")
    with open("configs/eeg_caueeg_v2.yaml") as fh:
        print(study.development_v2(yaml.safe_load(fh), resume="--resume" in sys.argv))
