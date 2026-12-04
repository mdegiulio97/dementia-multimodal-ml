# Analysis plan v2: re-appraising the CAUEEG benchmark (age, external validity, repeated persons)

Version 2, frozen by the git tag `eeg-leakage-plan-v2` before any analysis it adds is run on real
data and before any locked set is opened. It extends `docs/analysis_plan_eeg_leakage.md`
(version 1, tag `eeg-leakage-plan-v1`); everything in version 1 still holds unless this document
says otherwise. Changes after the tag go only in the "Deviations" section, with a date and a reason.

CAUEEG: Kim, Youn & Paik 2023, NeuroImage 272:120054, doi:10.1016/j.neuroimage.2023.120054.

## 1. Questions

The dataset's authors defined the benchmark, published the person overlap between its splits and
a no-overlap test split, and fed age into their network (CEEDNet). Three questions remain open.

1. **How much does EEG add over age?** No model with age alone is reported for CAUEEG. Their
   ablation (Table 9, validation) gives 56.74% accuracy with age and 52.46% without.
2. **Do the models hold outside CAUEEG?** No external test is reported.
3. **Do repeated persons inflate the results?** The authors compared the full and the no-overlap
   test sets (accuracy, one run per model) and concluded that the overlap "did not unfairly bias or
   inflate the results". They did not score the 28 overlapping test recordings on their own, report
   intervals, or test a mechanism.

## 2. What version 1 fixes and still holds

Data, preprocessing, segments, features, the logistic-regression and LightGBM search grids, the
age-only model, the tasks (`3class`, `MCI_vs_Normal`, `Dementia_vs_Normal`), the primary comparisons
P1–P3, the secondary comparisons, the statistics (percentile bootstrap 95%, 1,000 resamples, unit
recording for CAUEEG and participant for the open cohorts, seed 0), the reading rules and the locked
sets. Version 2 adds models, comparisons and hypotheses; it removes nothing.

## 3. Data already seen and not yet seen

| Already seen (development; reported as such, never as confirmatory) | Not yet seen |
|---|---|
| CAUEEG training split: P1 and secondary 2 for logistic regression and LightGBM (searched and fixed); age-only cross-validation | CAUEEG standard test (118), no-overlap test (90), the 28 overlapping test recordings |
| CAUEEG validation split (118 after drops; 81 no-overlap, 37 overlapping with training): standard vs no-overlap and overlapping-only AUC, logistic regression and LightGBM searched | ds004504 as external test of a CAUEEG model; CAUEEG as external test of a ds004504 model |
| ds004504 → ds006036 known identity, logistic regression and LightGBM searched | every label permutation; every k-NN and EEGNet result; every EEG-plus-age result; LightGBM fixed on ds004504 → ds006036 and on the validation split |

Development hints, written here so they cannot be re-read as confirmations (validation split,
LightGBM searched, AUC): overlapping-only vs no-overlap, `MCI_vs_Normal` 0.893 (26 recordings) vs
0.598 (62); `Dementia_vs_Normal` 0.992 (23) vs 0.862 (53); `3class` 0.762 (37) vs 0.705 (81).
Age-only cross-validated AUC on training: 0.70 (`3class`), 0.75 (`MCI_vs_Normal`), 0.81
(`Dementia_vs_Normal`).

## 4. New models

- **k-nearest neighbours**: StandardScaler → k-NN, k = 5, no feature selection, never searched.
- **LightGBM fixed**: the package's fixed-hyperparameter LightGBM (200 trees, learning rate 0.05,
  15 leaves, as in `classify._model`), already used in version 1 as sensitivity.
- **EEGNet** (braindecode) on exactly the epochs of the spectral features (same selection of at
  most 60 per recording), resampled to 100 Hz, z-scored per channel per recording over its kept
  epochs. Training: AdamW, learning rate 1e-3, weight decay 1e-3, batch 64, at most 15 epochs,
  early stopping (patience 4) on 20% of the training recordings held out by recording. A recording's
  probability is the mean over its epochs. EEGNet receives no age. CPU unless a GPU is available.
- Capacity axis for every comparison where the model is run: logistic regression (searched),
  LightGBM fixed, LightGBM searched, k-NN, EEGNet.

## 5. EEG plus age

Age is appended as one feature column to the spectral features and passes through the same
pipeline (scaling, selection, search) as every other feature. Not for EEGNet.

## 6. Comparisons and hypotheses

All hypotheses below were written before the data they use were analysed (section 3).

**H-age (estimation, locked set).** For each task and for logistic regression, LightGBM fixed,
LightGBM searched and k-NN: AUC of age only, EEG only and EEG plus age on the same test recordings.
Primary: the no-overlap test (90), so that repeated persons do not inflate the EEG side of the
comparison. Secondary: the standard test (118). Increments EEG − age and (EEG plus age) − age with
a paired bootstrap over recordings. Accuracy on `3class` is reported next to AUC, for comparison
with the published accuracies. No directional prediction.

**H-ext (estimation, locked sets).** Forward: version 1 P3 unchanged (fit on CAUEEG no-overlap
training plus no-overlap validation, `Dementia_vs_Normal`; home = CAUEEG no-overlap test; external
= ds004504 AD vs CN, 65 people). Reverse: version 1 secondary 5 (fit on ds004504 AD vs CN; home =
ds004504 person-grouped 5-fold cross-validation; external = CAUEEG no-overlap test as primary,
standard test as secondary). Each direction with EEG, age only and EEG plus age, and with every
model on the capacity axis (EEGNet with EEG only). Drop = home − external, independent bootstraps.

**H1 (confirmatory, locked set).** On the CAUEEG standard test, AUC on the 28 overlapping
recordings minus AUC on the 90 no-overlap recordings, independent bootstrap of the two subsets.
Model: LightGBM searched. `3class` macro AUC primary; `MCI_vs_Normal` and `Dementia_vs_Normal`
secondary. A subset that lacks any class of a task (one class for a binary task, fewer than three for the three-class task) is reported as "not estimable" for that task. With 28
recordings the CI will be wide; stated, not corrected. Reported next to it, as context: the same
contrast for every other model on the capacity axis, version 1 P2 (all − no-overlap, paired) and,
**as a case-mix control, the same contrast for the age-only model**: overlapping recordings may
differ from the others in severity or age, so a contrast shown also by age alone is not evidence of
leakage.

**H2 (confirmatory, open data, not yet run).** ds004504 → ds006036 known-identity design of version
1 secondary 6, rerun under person-level random labels: each person gets a label drawn by permuting
the person labels (class counts kept), the same label on both recordings. Only the persons of the task's classes (AD and CN) are permuted, so every permutation analyses the same people as the real analysis; FTD persons never enter it. For permutation p,
d_p = AUC on seen people − AUC on unseen people. Reported per model: median and 2.5/97.5 percentiles
of d_p, of the seen AUC and of the unseen AUC; the share of permutations with d_p > 0; the observed
d with real labels and the share of d_p at least as large. H2 holds for LightGBM searched if
d_p > 0 in at least 95% of permutations. Logistic regression searched and k-NN get the same
statistics without a directional prediction (logistic regression already shows a real seen − unseen
difference on development data). 100 permutations.

**Mechanism on CAUEEG (descriptive, training split).** Labels permuted between recordings (class
counts kept), `3class`, epoch-level vs recording-level folds as in P1, fixed hyperparameters
(logistic regression fixed, LightGBM fixed, k-NN), 20 permutations. Epoch-level AUC above 0.5
under permuted labels can only come from recognising the recording. CAUEEG person identity is not
used (it is not available and is not reconstructed).

**H3 (descriptive).** Inflation (P1, P2, H1, known identity) and the permutation statistics against
model, ordered logistic regression → LightGBM fixed → LightGBM searched → k-NN; EEGNet placed on
the same axis without a directional hypothesis.

**Epoch-level split, short replication.** P1 with k-NN and EEGNet added. EEGNet on `3class` only,
as in version 1 (run time). Kim et al. 2023 §4.4 is the original finding.

**Permutation seeds.** Permutation p shuffles labels with seed 1 + p; folds, inner searches and
models keep seed 0, so every permutation uses the folds and pipeline of the real analysis.

## 7. Reading rules

- Version 1 rules unchanged: an inflation or contrast is **material** if its CI excludes 0 and its
  estimate is at least 0.05 AUC; transfer **fails** if the external AUC CI includes 0.5 or the drop is
  at least 0.10 AUC; EEG **adds to age** if the CI of (EEG AUC − age-only AUC) excludes 0.
- (EEG plus age) − age is **material** by the same materiality rule.
- H1 is supported if the LightGBM `3class` contrast is material and the age-only contrast is not.
  If both are material, the result is reported as "not separable from case mix".
- H2 rule as in section 6.
- Primary comparisons of version 1 plus H1, H2 and H-age: no multiplicity correction; every CI is
  reported. Everything else is descriptive.

## 8. Execution order and locked sets

Code final and tested → development analyses of section 3, right column, that use open or
training data (permutations, k-NN, LightGBM fixed, EEGNet, EEG plus age on validation) → final
evaluation rehearsed on the validation split with the same code path → Michele's explicit yes →
the locked sets `caueeg_test` (standard, no-overlap and overlapping test recordings, reverse
transfer) and `ds004504_external` (forward transfer) opened once each. Every model is fitted before
the lockbox opens; after the opening only scoring runs. A crash after an opening is recorded as a
deviation and decided with Michele; it is never followed by a silent rerun In the rehearsal, ds004504 as the external test of a CAUEEG model stays locked: the forward
transfer is scored on a stand-in, ds004504 with labels permuted between persons (fixed seed), and
reported as development data, not as a result; the reverse transfer (ds004504 → CAUEEG validation)
is development data. Before the test run fits anything, the lockbox is checked (tag present, neither
set opened) and a preflight on metadata checks what scoring depends on: ages present, identical
feature columns in CAUEEG and ds004504, windows for every recording; the class counts of every
scored subset are recorded. The lockbox is checked again right before opening. After the opening an
error in one comparison is recorded in the output as an error and the other comparisons go on;
fitted networks are moved to the CPU before the opening.

## 9. Reporting

Every result whatever its direction, labelled confirmatory (locked or not yet run at the tag) or
development (already seen). Numbers of recordings and epochs used and dropped. Only aggregates of
CAUEEG leave the analysis computer. Limits stated: CAUEEG has no person identifiers, so which of the
28 overlapping recordings changed diagnosis cannot be known; in ds004504 → ds006036 person and
condition change together.

## Deviations

None.
