"""Final evaluation of analysis plan v2.

    uv run --extra dl python pipelines/eeg_caueeg_final.py --part validation   # rehearsal
    uv run --extra dl python pipelines/eeg_caueeg_final.py --part test         # ONCE

``--part test`` opens the locked sets caueeg_test and ds004504_external, which can never be
opened again: run it only after Michele's explicit yes. Every model is fitted before the
opening. Writes results/caueeg/final_[rehearsal_]aggregate.json (aggregates only).
"""

import argparse

import yaml

from dementia_ml.eeg import final

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=["validation", "test"], required=True)
    args = ap.parse_args()
    with open("configs/eeg_caueeg_final.yaml") as fh:
        print(final.run(yaml.safe_load(fh), part=args.part))
