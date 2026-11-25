"""Known-identity repeat test: train on ds004504 (eyes closed), score ds006036 (same people,
eyes open with photic stimulation) for people seen versus not seen in training.

    uv run python pipelines/eeg_repeat_ds006036.py

Needs the raw recordings of both OpenNeuro datasets under DEMENTIA_ML_DATA/eeg/.
Writes results/open/eeg_repeat_ds006036.json (aggregates only).
"""

import yaml

from dementia_ml.eeg import cohorts, repeat

if __name__ == "__main__":
    with open("configs/eeg_repeat.yaml") as fh:
        cfg = yaml.safe_load(fh)
    a, b = cohorts.feature_table("ds004504"), cohorts.feature_table("ds006036")
    root = cohorts.paths.data_root() / "eeg"
    version = "+".join(cohorts._version(c, root / c) for c in ("ds004504", "ds006036"))
    print(repeat.run(cfg, a, b, data_version=version))
