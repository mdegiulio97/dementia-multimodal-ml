"""CAUEEG leakage study, development run (no locked test set is opened).

    uv run python pipelines/eeg_caueeg_leakage.py [--resume]

Needs CAUEEG under CAUEEG_ROOT (data-use agreement; never in the repository).
Writes results/caueeg/leakage_dev_aggregate.json (aggregates only).
"""

import sys

import yaml

from dementia_ml.eeg import study

if __name__ == "__main__":
    with open("configs/eeg_caueeg.yaml") as fh:
        print(study.development(yaml.safe_load(fh), resume="--resume" in sys.argv))
