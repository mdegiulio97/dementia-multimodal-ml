"""Schematic of the pre-registered audit protocol (manuscript Fig. 1). No data are read.

    uv run python pipelines/eeg_protocol_figure.py

Writes figures/caueeg/protocol_schematic.png.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from dementia_ml import paths  # noqa: E402

OUT = paths.REPO_ROOT / "figures" / "caueeg"
C_DEV, C_LOCK, C_SCORE, C_CHECK = "#dbe9f4", "#f6d8cc", "#e3f1df", "#f2f2f2"


def box(ax, x, y, w, h, text, color, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=color, ec="#444",
                                lw=1))  # fmt: skip
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5,
            weight="bold" if bold else "normal", wrap=True)  # fmt: skip


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12,
                                 color="#444", lw=1))  # fmt: skip


def main():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # Timeline
    stages = [
        (0.2, "1  Analysis plan\nfrozen (git tag)", C_DEV),
        (2.4, "2  Development\ntraining + validation only\nmodels, search, controls", C_DEV),
        (4.6, "3  Rehearsal\nvalidation as test,\nexternal labels permuted", C_DEV),
        (6.8, "4  Lockbox opened once\n(logged; tag required)", C_LOCK),
        (9.0, "5  Scoring only\nno refitting", C_SCORE),
    ]
    for x, t, c in stages:
        box(ax, x, 3.7, 1.8, 1.1, t, c, bold=True)
    for (x, _, _), (nx, _, _) in zip(stages[:-1], stages[1:], strict=True):
        arrow(ax, x + 1.85, 4.25, nx - 0.05, 4.25)

    # Checks
    checks = [
        "A  Seen vs new persons\nin the official test split\n(+ age-only control)",
        "B  Known-identity\nre-identification\n(ds004504 → ds006036,\nperson-level permutations)",
        "C  Split by window\nvs by recording\n(+ permuted labels)",
        "D  Age only vs EEG\nvs EEG + age",
        "E  Cross-cohort transfer\nCAUEEG ⇄ ds004504",
        "F  Validation vs test,\nmodel choice on test",
    ]
    w, gap = 1.62, 0.16
    for i, t in enumerate(checks):
        x = 0.2 + i * (w + gap)
        box(ax, x, 0.5, w, 1.6, t, C_CHECK)
    ax.text(5.5, 2.45, "Audit checks (pre-specified; computed on development data, "
            "then once on the locked sets)", ha="center", fontsize=9, style="italic")  # fmt: skip
    arrow(ax, 5.5, 3.65, 5.5, 2.65)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "protocol_schematic.png", dpi=300)
    print(OUT / "protocol_schematic.png")


if __name__ == "__main__":
    main()
