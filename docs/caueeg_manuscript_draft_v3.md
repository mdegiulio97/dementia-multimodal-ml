# Auditing a clinical EEG benchmark before trusting it: person recurrence, age and cross-cohort transfer in CAUEEG

Draft v3, 04/12/2026 (v2 + declarations, AI statement, title page). Target: Brain Topography, Original Article. Fallback: Journal of Neuroscience Methods.
Numbers from `results/caueeg/final_aggregate.json`, `results/caueeg/leakage_dev_v2_aggregate.json`,
`results/open/eeg_repeat_v2.json`, `results/open/eeg_repeat_ds006036.json`. Citation keys refer to
`docs/caueeg_manuscript_refs_v1.bib`. Before submission: push branch and tag (Michele's ok), tagged release with the audit modules.

**Michele Maria De Giulio**^1,2^ (ORCID 0009-0004-7712-7576)

^1^ Dipartimento di Neuroscienze, Metabolic Intelligence Lab, Università Cattolica del Sacro Cuore,
Largo Francesco Vito 1, 00168 Rome, Italy
^2^ UOC Fisica per le Scienze della Vita, Fondazione Policlinico Universitario "A. Gemelli" IRCCS,
00168 Rome, Italy

Corresponding author: Michele Maria De Giulio, michelemaria.degiulio@unicatt.it

## Abstract

Public EEG benchmarks for dementia are usually judged by a single test score. We asked what such a
score measures on CAUEEG, a public resting-state EEG benchmark for normal cognition, mild
cognitive impairment (MCI) and dementia. We froze an analysis plan with a version-control tag,
developed all models on the training and validation splits, rehearsed the full evaluation with the
validation split in place of the test split, and then opened the official test split and an
external cohort (OpenNeuro ds004504) once. Five classifiers (logistic regression, two LightGBM
variants, k-nearest neighbours on spectral features, and EEGNet) were scored on three tasks. In the
official test split, recordings of persons who also appear in training scored higher than recordings
of new persons (MCI vs normal: +0.19 to +0.24 AUC), while an age-only model showed no such gap; the
official score was inflated by at most 0.06 because these persons make up a quarter of the test
split. On a second public release of the same persons (ds006036), models recognised individuals even
when diagnostic labels were permuted. For MCI, EEG alone did not outperform age alone (AUC 0.70–0.75
vs 0.81). EEG classifiers transferred between CAUEEG and ds004504 in both directions (AUC 0.80–0.92),
whereas age did not (0.44 and 0.09). Validation and test splits disagreed systematically. We release
the protocol as open-source code and recommend reporting person-level splits, an age-only baseline
and external transfer alongside benchmark scores.

**Keywords:** EEG; dementia; mild cognitive impairment; data leakage; benchmark; reproducibility

## 1 Introduction

Resting-state EEG is cheap, non-invasive and widely available, which makes it an attractive
candidate for screening cognitive decline (Babiloni2020IFCN). Machine-learning studies report
high accuracies for separating normal cognition, MCI and dementia, and public benchmarks such as
CAUEEG (Kim2023CAUEEG) let groups compare models on the same data. A benchmark score, however, is
only as informative as the split behind it. In clinical machine learning, information shared between
training and test data repeatedly inflates reported performance (Kapoor2023leakage;
Varoquaux2018cvfailure; Roberts2021pitfalls), and EEG adds a specific risk: a recording carries a
signature of the person who produced it (daSilvaCastanheira2021fingerprint), so a model can score
well by recognising people rather than disease (Saeb2017usecase; Brookshire2024leakage).

For CAUEEG some of these issues are known. Its authors report that 28 persons contribute recordings
to both the training and test sets of the official split, 23.7% of the test recordings, and they
provide a no-overlap test set on which accuracy changed little (Kim2023CAUEEG). They also show that
splitting 30-s windows rather than recordings gives near-perfect accuracy. Benchmarks built on
CAUEEG nonetheless either reuse the official split (Tveter2026shift) or re-split it treating each
recording as a subject (Wang2026ADformer), and none discusses recurring persons. Del Pup and
colleagues compared partitioning schemes on four other EEG datasets and showed that subject-based,
nested validation matters (DelPup2025partitioning). Zare used CAUEEG as a within-cohort stress test
for EEG foundation models with targeted negative controls, but split it by recording because person
identifiers were unavailable, treated person overlap only as a sensitivity analysis, and did not
evaluate transfer between cohorts (Zare2026negcontrol, preprint).

Three questions remain open. First, how large is the advantage of recurring persons when it is
measured directly, within the same test split and against a control that cannot recognise people?
Second, how much does EEG add over age, which differs strongly between diagnostic groups and is an
input to the original CAUEEG models (Kim2023CAUEEG) but has not been reported as a baseline on its
own? Third, does what a model learns on CAUEEG hold in another cohort? We address these questions
with a pre-registered audit protocol in which the test data are opened once, after a rehearsal, and
every check is specified in advance. The protocol is implemented in an open-source Python package so
that it can be applied to other EEG benchmarks.

## 2 Materials and methods

### 2.1 Audit protocol

The protocol has five stages (Fig. 1). (i) An analysis plan fixing data, models, tasks, metrics,
hypotheses and decision rules was committed and tagged in version control before any locked data
were scored; the tagged plan is public in the code repository (Sect. 2.5). (ii) All model development, including
hyperparameter search and every control analysis, used the training and validation splits only.
(iii) A rehearsal ran the complete final evaluation with the validation split in place of the test
split and with the external cohort's labels permuted, to expose errors before the locked sets were
opened; it completed without errors. (iv) The locked sets, the CAUEEG test split and ds004504 as an
external test cohort, were opened once. The software refuses to open a locked set if the plan tag is
missing or if the set appears in a local opening log, and appends each opening to that log. (v)
After opening, models were only scored; nothing was refitted, except deterministic one-feature
age-only models declared in the plan.

Six checks were specified in the plan (Fig. 1, A–F):

- **A. Seen versus new persons.** Within the official test split, AUC on recordings of persons who
  also appear in training was compared with AUC on recordings of new persons, using the published
  no-overlap list. The same contrast for an age-only model served as a case-mix control: if the
  recurring recordings were simply easier cases, the age-only model should also score higher on
  them. We also report inflation, the difference between the official score and the no-overlap
  score.
- **B. Known-identity re-identification.** ds004504 (eyes closed) and ds006036 (eyes open, photic
  stimulation) are two public releases from the same cohort (Miltiadous2023data; ds006036). Models
  were trained on ds004504 recordings in five person-grouped folds and scored on the ds006036
  recordings of persons whose first recording was in training (seen) or not (new). To test whether a
  seen–new gap reflects recognition of persons, diagnostic labels were permuted between persons 100
  times, keeping class counts and giving each person the same label on both recordings.
- **C. Window versus recording splits.** Cross-validation on the CAUEEG training split with windows
  assigned to folds independently of their recording, compared with folds grouped by recording, with
  true labels and with labels permuted between recordings (20 permutations).
- **D. Age.** On new persons of the test split, AUC of age alone, of EEG alone and of EEG plus age.
- **E. Cross-cohort transfer.** Models trained on CAUEEG (dementia vs normal) were scored on
  ds004504 (Alzheimer's disease vs controls), and models trained on ds004504 were scored on the new
  persons of the CAUEEG test split.
- **F. Validation versus test, and model choice on the test split.** AUC on new persons in the
  validation and test splits, with identical training; and the optimism of choosing among 40
  candidate configurations by their test score rather than their validation score.

### 2.2 Data

**CAUEEG.** The CAUEEG dataset (Kim2023CAUEEG) contains clinical resting-state recordings labelled
normal, MCI or dementia, with an official training/validation/test split and a no-overlap test list
(Table 1).
Data were used under the provider's academic licence; only aggregate results leave the analysis
machine. After preprocessing, the three-class task included 942 recordings in training and 118 in
the test split, of which 90 belong to new persons and 28 to persons also present in training. The
binary tasks used the corresponding subsets (MCI vs normal: 697 training recordings, 87 test, 68 new;
dementia vs normal: 610, 77 and 57). The training split held 365 normal, 332 MCI and 245 dementia
recordings.

**OpenNeuro.** ds004504 (Miltiadous2023data; ds004504) provides eyes-closed resting-state EEG from
persons with Alzheimer's disease, frontotemporal dementia and cognitively normal controls; ds006036
provides eyes-open recordings with photic stimulation from the same cohort (ds006036). Only
Alzheimer's disease (36) and controls (29) entered the analyses (65 persons). That the ds006036
recordings belong to the same persons was verified from the data: for 88 persons present in both
releases, the second recording's mean spectral profile was most correlated with the same person's
first recording in 87.5% of cases (chance 1.1%).

### 2.3 Features and models

Recordings were re-referenced to the average of 19 scalp channels (10–20 system), band-pass
filtered at 1–45 Hz and resampled to 200 Hz, without artefact subspace reconstruction or ICA. They
were cut into 4-s windows with 50% overlap; windows exceeding 500 µV peak to peak on any channel were
rejected, and at most 60 windows per recording were kept (seeded random choice, identical across
analyses). For each channel we computed relative power in the delta (1–4 Hz), theta (4–8), alpha
(8–13), beta (13–30) and gamma (30–45) bands, the theta/alpha ratio and spectral entropy, and for
each recording the peak alpha frequency: 134 features in all. Five classifiers spanned a range of capacity: logistic
regression with feature selection and a searched regularisation strength; LightGBM with fixed
hyperparameters (200 trees, learning rate 0.05, 15 leaves); LightGBM with searched hyperparameters
and feature selection; k-nearest neighbours (k = 5, standardised features, no selection); and EEGNet
(Lawhern2018EEGNet; Schirrmeister2017braindecode) on the same windows resampled to 100 Hz, trained
with AdamW and early stopping on 20% of the training recordings, with a recording's probability
taken as the mean over its windows (Ke2017LightGBM; Pedregosa2011sklearn; Gramfort2013MNE). For
EEG-plus-age models, age was appended as one feature column; in the models with feature selection it
was therefore a candidate feature that selection could discard, which happened for the models
trained on ds004504. EEGNet received no age.

### 2.4 Tasks and statistics

Tasks were three-class (normal, MCI, dementia; one-vs-rest macro AUC), MCI vs normal and dementia vs
normal. The unit of analysis was the recording for CAUEEG and the person for the OpenNeuro cohorts.
Intervals are 95% percentile bootstrap intervals over 1,000 resamples (seed 0); differences were
bootstrapped jointly. Permutation results are summarised by the median and the 2.5th–97.5th
percentiles of the null distribution. The plan fixed the reading rules: a difference
is material if its interval excludes zero and its estimate is at least 0.05 AUC; transfer fails if
the external AUC interval includes 0.5 or the AUC drops by at least 0.10; EEG adds to age if the
interval of the EEG minus age-only difference excludes zero. No correction for multiplicity was
applied, and all intervals are reported.

### 2.5 Software and use of AI tools

All analyses were run with the open-source package dementia-ml
(https://github.com/mdegiulio97/dementia-multimodal-ml; archived on Zenodo,
https://doi.org/10.5281/zenodo.24342698). The analyses used version 0.11.0 plus the audit modules
described here, which will be included in the next tagged release before publication.

AI-based tools were used as support under the author's direction: for literature searches and for
assistance in writing parts of the analysis code. Every search result and citation was checked
against the original source, and all code was reviewed and tested by the author before use. The
study design, the interpretation of the results and the writing and revision of the manuscript are
the author's own, and the author takes full responsibility for the content of the article.

## 3 Results

### 3.1 Recurring persons score higher, and age does not explain it

In the official test split, recordings of persons seen in training obtained higher AUCs than
recordings of new persons (Fig. 2). For MCI vs normal the difference was +0.24 for both LightGBM
variants and k-NN (e.g. LightGBM fixed: 0.98 [0.90, 1.00] vs 0.73 [0.61, 0.85]; difference +0.24
[0.11, 0.38]) and +0.19 [0.00, 0.34] for logistic regression; for EEGNet the difference (+0.17) had
an interval including zero. In the three-class task the difference was about +0.12 for the
tree-based models and k-NN and zero for logistic regression. For dementia vs normal, AUC on seen
persons was at ceiling (1.00) and the differences were small (+0.02 to +0.08). The age-only model
showed no advantage on the recurring recordings in any task (MCI vs normal: −0.08 [−0.37, 0.16]),
which argues against an easier case mix. Because recurring persons are 28 of 118 test recordings,
the official score exceeded the no-overlap score by at most 0.06 (MCI vs normal, LightGBM fixed:
+0.06 [0.02, 0.12]) and by 0.01–0.03 for dementia vs normal.

### 3.2 Models recognise persons across recordings

In the ds004504 → ds006036 design, AUC on seen persons exceeded AUC on new persons by +0.14
[0.06, 0.24] for LightGBM fixed, +0.13 [0.05, 0.22] for k-NN and +0.13 [0.04, 0.23] for EEGNet
(Fig. 3); with searched hyperparameters the gap was smaller (logistic regression +0.03, LightGBM
+0.12). When diagnostic labels were permuted between persons, AUC on new persons fell to chance
while AUC on seen persons stayed high, and the seen–new gap became larger than with true labels
(medians 0.37–0.51; positive in 100% of permutations for every model). With no diagnostic signal
left to learn, the remaining gap can only come from recognising the person.

### 3.3 Window splits inflate performance even without signal

On the CAUEEG training split, assigning windows rather than recordings to folds raised the AUC of
k-NN by 0.17 (three-class), 0.18 (MCI vs normal) and 0.08 (dementia vs normal) (Fig. 4). With labels
permuted between recordings, window-level cross-validation still produced median AUCs of 0.60
(logistic regression), 0.74 (LightGBM fixed) and 0.87 (k-NN), whereas recording-level cross-validation
stayed at chance (0.49). In the three-class task EEGNet was barely affected (+0.02).

### 3.4 For MCI, EEG does not beat age

On new persons of the test split, age alone reached an AUC of 0.81 [0.70, 0.91] for MCI vs normal,
above every EEG-only model (0.73–0.75) (Fig. 5). Adding age to EEG returned the models to the level
of age alone (0.81–0.85). For dementia vs normal and the three-class task the picture reversed: EEG
alone exceeded age (dementia: 0.95–0.98 vs 0.91; three-class: 0.79–0.81 vs 0.76), and EEG plus age
improved over age by 0.06–0.085.

### 3.5 EEG transfers between cohorts; age does not

Classifiers trained on CAUEEG separated Alzheimer's disease from controls in ds004504 with AUCs of
0.83–0.89 (EEGNet 0.86), and classifiers trained on ds004504 reached 0.80–0.92 on new persons of the
CAUEEG test split (Fig. 6). Age transferred in neither direction: 0.44 [0.30, 0.57] from CAUEEG to
ds004504 and 0.09 [0.02, 0.19] in the reverse direction, i.e. the direction of the age–diagnosis
association was opposite in the two cohorts. Adding age to EEG did not improve transfer and lowered
it slightly in the forward direction (e.g. LightGBM fixed 0.89 → 0.83).

### 3.6 Validation and test splits disagree; choosing on the test split is cheap

With identical training, AUC on new persons was higher in the test split than in the validation
split for every task–model combination examined (9 of 9; Fig. 7). For MCI vs normal, validation AUCs
of 0.52–0.58 contrasted with test AUCs of 0.70–0.74; for dementia vs normal, 0.80–0.86 against
0.90–0.97. Choosing the best of 40 candidate configurations by test score instead of validation score gained little: 0.006
(three-class), 0.013 (MCI vs normal) and 0.000 (dementia vs normal), with intervals including
zero.

## 4 Discussion

The CAUEEG benchmark largely holds up. The official scores are inflated only modestly by recurring
persons, EEG classifiers trained on it transfer to an independent cohort, and selecting models on the
test split would have bought almost nothing. The audit nevertheless changes how its scores should be
read, in three ways.

First, models recognise people. The advantage of recurring persons reached 0.24 AUC for MCI, was absent for a model that sees only age, and appeared in a separate cohort where
identity is known and labels can be permuted. The CAUEEG authors' no-overlap comparison was right
that the overall score barely moves (Kim2023CAUEEG); the reason is that recurring persons are few,
not that models ignore identity. On a benchmark with more recurrence, or with repeated visits by
design, the same models would report substantially optimistic numbers.

Second, for MCI the relevant comparison is age. Age alone separated MCI from normal cognition better
than any EEG-only model we tested, and EEG plus age did not clearly exceed it. Studies reporting MCI
results on CAUEEG should therefore report an age-only baseline. Age also behaved as a shortcut in
the sense of Geirhos2020shortcut: helpful within one cohort, reversed in the other. Models that
include age as an input, as the original CEEDNet models do (Kim2023CAUEEG), may look better on the
benchmark than they would elsewhere.

Third, one split is a weak basis for a ranking. The same models scored systematically higher on the
test split than on the validation split. Neither split is wrong; they sample a heterogeneous clinical
population differently. Reporting several splits, or intervals that include split variability
(Bouthillier2021variance), would make rankings on CAUEEG more trustworthy.

Window-level splitting inflated performance strongly, up to an AUC of 0.87 without any signal, as
reported before for CAUEEG and other EEG data (Kim2023CAUEEG; DelPup2025partitioning;
Brookshire2024leakage). Our contribution here is the permutation control, which shows that the
inflation does not need disease information at all.

**Practical checklist.** For clinical EEG benchmarks we suggest: (1) split by person, and when the
benchmark does not, report seen and new persons separately; (2) report an age-only (and, where
relevant, sex-only) baseline; (3) test transfer to at least one external cohort; (4) freeze the
analysis plan and open the test data once, after a rehearsal; (5) run label-permutation controls for
any split that could share information; (6) report results on more than one split or with
split-aware intervals.

**Limitations.** The external cohort is small (65 persons) and covers only dementia vs normal, so
transfer intervals are wide and MCI transfer is untested. In the known-identity design, person and
recording condition change together. In CAUEEG we cannot know whether recurring persons changed
diagnosis between recordings; the authors report that 21% of them did. Age was a candidate feature rather
than forced into the models. We audited one benchmark; the protocol is general, but its findings may
not be. The test data were opened once, as planned, so no analysis could be repeated on them.

## 5 Conclusions

A single score on CAUEEG hides three things: models recognise recurring persons, age alone matches
EEG for MCI, and validation and test splits disagree. EEG classifiers nonetheless transfer between
cohorts, which age does not. A pre-registered audit with a once-opened test set, seen-versus-new
contrasts, an age-only baseline and external transfer costs little and should accompany benchmark
results in clinical EEG.

## Statements and declarations

- **Funding:** The author did not receive support from any organization for the submitted work.
- **Competing interests:** The author has no relevant financial or non-financial interests to disclose.
- **Ethics approval and consent:** This study used only de-identified data shared by the original
  studies (Kim2023CAUEEG; Miltiadous2023data). Ethical approval and participant consent were
  obtained by those studies. CAUEEG was used under the provider's academic data use agreement.
- **Data availability:** CAUEEG is available from its authors under a data use agreement;
  ds004504 and ds006036 are public on OpenNeuro. Only aggregate results are shared.
- **Code availability:** dementia-ml, https://github.com/mdegiulio97/dementia-multimodal-ml
  (Zenodo: https://doi.org/10.5281/zenodo.24342698), MIT licence; the pre-registered analysis plan
  is the tag `eeg-leakage-plan-v2`.
- **Author contributions:** Michele Maria De Giulio conceived the study, wrote the software,
  performed the analyses and wrote the manuscript.

## Figures

1. `figures/caueeg/protocol_schematic.png`: audit protocol.
2. `figures/caueeg/overlap_contrast_test.png`: seen vs new persons, test split.
3. `figures/caueeg/repeat_known_identity.png`: known identity and permutations.
4. `figures/caueeg/epoch_vs_recording.png`: window vs recording splits.
5. `figures/caueeg/age_increment_test.png`: age only, EEG, EEG plus age.
6. `figures/caueeg/transfer_test.png`: cross-cohort transfer.
7. `figures/caueeg/validation_vs_test_new_persons.png`: validation vs test.
