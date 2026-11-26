# Analysis plan: EEG leakage and external validity across cohorts

Version 1, frozen by the git tag `eeg-leakage-plan-v1` before any CAUEEG signal sample is read.
Changes after the tag go only in the "Deviations" section at the end, with a date and a reason.

## 1. Question

How much of the accuracy of resting-state EEG classifiers of mild cognitive impairment (MCI) and
dementia comes from data leakage, and does a leakage-safe classifier of dementia versus normal
cognition keep its accuracy in an independent cohort?

## 2. Data

| Cohort | Use | Recordings | Labels |
|---|---|---|---|
| CAUEEG (Kim, Youn & Paik 2023, NeuroImage, doi:10.1016/j.neuroimage.2023.120054), data version `annotation.json sha256:6d53e7ee3d1f` | leakage; transfer | dementia task: 1,187 (459 Normal, 417 MCI, 311 Dementia) | official labels and splits |
| OpenNeuro ds004504 v1.0.9 (CC0) | transfer; known-identity repeat | 88 people (36 AD, 23 FTD, 29 CN), eyes closed | AD → Dementia, CN → Normal; FTD not used in the transfer |
| OpenNeuro ds006036 (CC0) | known-identity repeat | the same 88 people, eyes open, photic stimulation | as ds004504 |

CAUEEG official dementia splits: train 950 (367/334/249), validation 119, test 118 (standard) or
82 and 90 (no-overlap). The no-overlap split removes the recordings of people who also appear in
training: 37 validation and 28 test recordings. CAUEEG has no person identifiers and no attempt
is made to reconstruct them.

Age differs between CAUEEG classes (median 65 Normal, 75 MCI, 78 Dementia years). Every task
therefore reports an age-only model.

Only aggregates of CAUEEG leave the analysis computer (data-use terms).

## 3. Segments and preprocessing (identical for all cohorts)

- **CAUEEG segments.** Event onsets are converted to the EDF clock (onsets after a pause are
  shifted back by the summed pause length; verified on the metadata). Kept: time with eyes closed
  (between "Eyes Closed" and the next "Eyes Open" or "Paused"), outside photic stimulation
  ("Photic On" to "Photic Off") and hyperventilation ("HV … On" to "HV - Off"). Median 7.7 min
  per recording; 1,360 of 1,379 recordings have at least 1 min.
- **ds004504**: the whole raw recording (eyes closed). **ds006036**: the whole raw recording.
- **Channels**: Fp1 Fp2 F7 F3 Fz F4 F8 T3 C3 Cz C4 T4 T5 P3 Pz P4 T6 O1 O2; EKG and Photic dropped.
- **Filtering and reference**: average reference, band-pass 1–45 Hz, resampling to 200 Hz. No
  ASR or ICA (CAUEEG has none; the ds004504 derivatives are not used here).
- **Epochs**: 4 s with 50% overlap, inside kept segments only. An epoch is rejected if any channel
  exceeds 500 µV peak to peak. At most 60 epochs per recording (seeded random choice), the same
  epochs in every arm. Recordings with no epoch left are dropped and counted.
- **Features**: the package's spectral features per channel (relative power in delta 1–4,
  theta 4–8, alpha 8–13, beta 13–30 and gamma 30–45 Hz, theta/alpha ratio, spectral entropy)
  and the peak alpha frequency.

## 4. Models

- **Main model**: StandardScaler → SelectKBest(ANOVA F, k ∈ {10, 20, 50, all}) → logistic
  regression, C ∈ {0.01, 0.1, 1, 10}; hyperparameters chosen by inner 5-fold cross-validation
  grouped by recording (CAUEEG) or participant (open cohorts), scoring AUC.
- **Secondary models**: LightGBM (num_leaves {7, 15, 31} × learning rate {0.05, 0.1}, same
  pipeline); the package's fixed-hyperparameter models (sensitivity); EEGNet on the same epochs
  (P1 and P3 only).
- A recording's (or participant's) probability is the mean of its epoch probabilities.
- **Age-only model**: logistic regression on age.

## 5. Tasks

- `3class`: Normal / MCI / Dementia (CAUEEG).
- `MCI_vs_Normal` (CAUEEG).
- `Dementia_vs_Normal` (CAUEEG; transfer with ds004504 AD vs CN).

## 6. Primary comparisons

**P1, epoch-level versus recording-level folds.** CAUEEG training split (950 recordings),
`3class`, main model. Leaky arm: stratified 5-fold cross-validation over epochs, AUC computed over
epochs. Safe arm: 5-fold cross-validation grouped by recording, AUC computed over recordings.
Inflation = leaky − safe macro one-vs-rest AUC. Because recordings of one person can still fall
in different folds of the safe arm, the inflation is a **lower bound**.

**P2, official standard versus no-overlap test.** Main model fitted on the 950 training
recordings. Inflation = macro AUC on the standard test (118) − macro AUC on the no-overlap test
(90). AUC on the 28 overlapping recordings alone is reported too. With 28 recordings the CI will
be wide; this is stated, not corrected.

**P3, transfer.** `Dementia_vs_Normal`, main model fitted on CAUEEG no-overlap train +
validation. Drop = AUC on the CAUEEG no-overlap test − AUC on ds004504 AD vs CN (65 people).

## 7. Secondary comparisons

1. P1 and P2 for `MCI_vs_Normal` and `Dementia_vs_Normal`; P1 and P2 with LightGBM and with the
   fixed-hyperparameter models.
2. Scaling, feature selection and hyperparameter search fitted on all training rows before
   recording-level cross-validation versus inside each fold.
3. Model selection on the test set: among all models and grid points, the test AUC of the one
   chosen by test AUC versus the one chosen by validation AUC.
4. The validation split as a second natural experiment (119 / 82 / 37), labelled as development
   data.
5. Transfer in the reverse direction (ds004504 → CAUEEG no-overlap test); transfer restricted to
   CAUEEG recordings with an Alzheimer label (ad, load, eoad); both cohorts' internal leakage-safe
   estimates on the harmonised data.
6. Known-identity repeat: 5 participant-grouped folds on ds004504; AUC (AD vs CN) on ds006036
   recordings of people seen in training versus people held out. Person and condition change
   together; this is stated as a limit.
7. EEGNet for P1 and P3.
8. Calibration (Brier score; calibration intercept and slope for binary tasks) for every model on
   the test sets.

## 8. Statistics

- AUC (macro one-vs-rest for `3class`), balanced accuracy, Brier score.
- 95% percentile bootstrap CIs, 1,000 resamples. Unit: the recording (CAUEEG) or the participant
  (open cohorts). Inflations within one test set use a paired bootstrap; P3 uses independent
  bootstraps of the two test sets.
- Pre-declared reading: an inflation is **material** if its CI excludes 0 and its estimate is at
  least 0.05 AUC. Transfer **fails** if the ds004504 AUC CI includes 0.5 or the drop is at least
  0.10 AUC. EEG **adds to age** if the CI of (EEG AUC − age-only AUC) excludes 0.
- Three primary comparisons, no multiplicity correction; all CIs reported. Secondary comparisons
  are descriptive.
- Seed 0 everywhere; results files record data version, code commit and configuration.

## 9. Locked sets

The CAUEEG standard and no-overlap test sets and ds004504 as an external test are evaluated once,
after this plan is tagged and the code is final, through a lockbox that refuses a second opening.
Development uses only the CAUEEG training and validation splits and ds004504/ds006036 internal
cross-validation for the known-identity analysis.

## 10. Reporting

All primary and secondary results are reported whatever their direction, with the number of
recordings and epochs used and dropped. The paper will include a short evaluation checklist for
EEG diagnostic tools for MCI and dementia, derived from the measured inflations.

## Deviations

- 2026-11-26: extended by docs/analysis_plan_eeg_leakage_v2.md (tag eeg-leakage-plan-v2) before any locked set was opened; version 1 rules unchanged.
