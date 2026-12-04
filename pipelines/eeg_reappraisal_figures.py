"""Figures of the CAUEEG benchmark reappraisal (analysis plan v2), from aggregate files only.

    uv run python pipelines/eeg_reappraisal_figures.py

Reads results/caueeg/{final_aggregate,leakage_dev_v2_aggregate}.json and
results/open/eeg_repeat_v2.json; writes PNGs to figures/caueeg/.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dementia_ml import paths  # noqa: E402

R = paths.REPO_ROOT / "results"
OUT = paths.REPO_ROOT / "figures" / "caueeg"
TASKS = {"3class": "3 classes", "MCI_vs_Normal": "MCI vs normal",
         "Dementia_vs_Normal": "Dementia vs normal"}  # fmt: skip
MODELS = {"logreg": "Logistic", "lgbm_fixed": "LightGBM fixed", "lgbm": "LightGBM",
          "knn": "k-NN", "eegnet": "EEGNet"}  # fmt: skip
C1, C2, C3 = "#2a6f97", "#c8553d", "#7a7a7a"


def load(p):
    with open(R / p) as fh:
        return json.load(fh)


def ci(ax, x, e, color, label=None, marker="o"):
    ax.errorbar(x, e["estimate"], yerr=[[e["estimate"] - e["ci_low"]], [e["ci_high"] - e["estimate"]]],
                fmt=marker, color=color, capsize=3, label=label)  # fmt: skip


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print(OUT / name)


def overlap(final, dev):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (t, tl) in zip(axes, TASKS.items(), strict=False):
        for i, (m, _ml) in enumerate(MODELS.items()):
            c = final["official_split"][f"{t}/{m}"]["overlap_contrast"]
            ci(ax, i - 0.12, c["overlap_only"], C2, "seen persons" if i == 0 else None)
            ci(ax, i + 0.12, c["no_overlap"], C1, "new persons" if i == 0 else None)
        ax.set_xticks(range(len(MODELS)), MODELS.values(), rotation=30)
        ax.axhline(0.5, color=C3, lw=0.8, ls=":")
        ax.set_title(tl)
    axes[0].set_ylabel("AUC, CAUEEG test")
    axes[0].legend(loc="lower left")
    save(fig, "overlap_contrast_test.png")


def epoch(dev):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    rows = [
        (t, m) for t in TASKS for m in ("knn", "eegnet") if f"{t}/{m}" in dev["epoch_vs_recording"]
    ]
    for i, (t, m) in enumerate(rows):
        r = dev["epoch_vs_recording"][f"{t}/{m}"]["auc"]
        ci(a, i - 0.12, r["leaky"], C2, "split by window" if i == 0 else None)
        ci(a, i + 0.12, r["safe"], C1, "split by recording" if i == 0 else None)
    a.set_xticks(range(len(rows)), [f"{TASKS[t]}\n{MODELS[m]}" for t, m in rows], fontsize=8)
    a.set_ylabel("AUC, CAUEEG training data (CV)")
    a.legend()
    a.set_title("True labels")
    for i, n in enumerate(dev["epoch_null"].values()):
        for key, col, dx in (("epoch_auc", C2, -0.12), ("recording_auc", C1, 0.12)):
            q = n[key]
            b.errorbar(i + dx, q["median"], yerr=[[q["median"] - q["p2_5"]], [q["p97_5"] - q["median"]]],
                       fmt="s", color=col, capsize=3)  # fmt: skip
    b.set_xticks(range(len(dev["epoch_null"])), [MODELS.get(m.replace("_fixed", ""), m)
                                                 for m in dev["epoch_null"]])  # fmt: skip
    b.axhline(0.5, color=C3, lw=0.8, ls=":")
    b.set_title("Labels permuted between persons (3 classes, 20 perm.)")
    save(fig, "epoch_vs_recording.png")


def age(final):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (t, tl) in zip(axes, TASKS.items(), strict=False):
        ms = [
            k.split("/")[1] for k in final["age_increment"]["no_overlap"] if k.startswith(t + "/")
        ]
        for i, m in enumerate(ms):
            r = final["age_increment"]["no_overlap"][f"{t}/{m}"]
            for k, (key, col, lab) in enumerate((("age_only", C3, "age only"), ("eeg", C1, "EEG"),
                                                 ("eeg_age", C2, "EEG + age"))):  # fmt: skip
                ci(ax, i + (k - 1) * 0.2, r[key]["auc"], col, lab if i == 0 else None)
        ax.set_xticks(range(len(ms)), [MODELS[m] for m in ms], rotation=30)
        ax.set_title(tl)
    axes[0].set_ylabel("AUC, CAUEEG test, new persons")
    axes[0].legend(loc="lower left")
    save(fig, "age_increment_test.png")


def transfer(final):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, block, title in ((a, final["transfer_forward"], "CAUEEG → ds004504"),
                             (b, final["transfer_reverse"]["no_overlap"],
                              "ds004504 → CAUEEG test (new persons)")):  # fmt: skip
        keys = list(block)
        for i, k in enumerate(keys):
            col = C3 if k == "age" else (C2 if k.endswith("eeg_age") else C1)
            ci(ax, i, block[k]["external"]["auc"], col)
        ax.set_xticks(range(len(keys)), [k.replace("/", "\n") for k in keys], fontsize=7)
        ax.axhline(0.5, color=C3, lw=0.8, ls=":")
        ax.set_title(title)
    a.set_ylabel("AUC on the other cohort (dementia vs normal)")
    save(fig, "transfer_test.png")


def repeat(rep):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    ki = rep["known_identity"]
    for i, (_m, r) in enumerate(ki.items()):
        ci(a, i - 0.12, r["auc"]["seen"], C2, "seen persons" if i == 0 else None)
        ci(a, i + 0.12, r["auc"]["unseen"], C1, "new persons" if i == 0 else None)
    a.set_xticks(range(len(ki)), [MODELS[m] for m in ki])
    a.set_ylabel("AUC, ds004504 → ds006036")
    a.legend()
    a.set_title("Known identity")
    nl = rep["known_identity_null"]
    for i, (_m, r) in enumerate(nl.items()):
        q = r["d"]
        b.errorbar(i, q["median"], yerr=[[q["median"] - q["p2_5"]], [q["p97_5"] - q["median"]]],
                   fmt="s", color=C3, capsize=3, label="permuted labels" if i == 0 else None)  # fmt: skip
        b.plot(i, r["observed_d"], "o", color=C2, label="observed" if i == 0 else None)
    b.set_xticks(range(len(nl)), [MODELS[m] for m in nl])
    b.set_ylabel("seen − new AUC")
    b.legend()
    b.set_title("Person-level permutation (100)")
    save(fig, "repeat_known_identity.png")


def val_vs_test(final, dev):
    fig, ax = plt.subplots(figsize=(8, 4))
    ms = ["lgbm_fixed", "knn", "eegnet"]
    lab = []
    for j, t in enumerate(TASKS):
        for i, m in enumerate(ms):
            x = j * 4 + i
            ci(ax, x - 0.12, dev["validation_split"][f"{t}/{m}"]["overlap_contrast"]["no_overlap"], C3,
               "validation" if x == 0 else None)  # fmt: skip
            ci(ax, x + 0.12, final["official_split"][f"{t}/{m}"]["overlap_contrast"]["no_overlap"], C1,
               "test" if x == 0 else None)  # fmt: skip
            lab.append((x, f"{TASKS[t]}\n{MODELS[m]}"))
    ax.set_xticks([x for x, _ in lab], [s for _, s in lab], fontsize=6, rotation=45)
    ax.axhline(0.5, color=C3, lw=0.8, ls=":")
    ax.set_ylabel("AUC, new persons")
    ax.legend()
    save(fig, "validation_vs_test_new_persons.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    final, dev = load("caueeg/final_aggregate.json"), load("caueeg/leakage_dev_v2_aggregate.json")
    overlap(final, dev)
    epoch(dev)
    age(final)
    transfer(final)
    repeat(load("open/eeg_repeat_v2.json"))
    val_vs_test(final, dev)
