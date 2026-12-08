# Auditing a clinical EEG benchmark before trusting it: person recurrence, age and cross-cohort transfer in CAUEEG

Draft v8, 08/12/2026 (v7 + third technical and clinical review).
Citation keys refer to `docs/caueeg_manuscript_refs_v2.bib`.

**Michele Maria De Giulio**^1,2^ (ORCID 0009-0004-7712-7576)

^1^ Dipartimento di Neuroscienze, Metabolic Intelligence Lab, Università Cattolica del Sacro Cuore,
Largo Francesco Vito 1, 00168 Rome, Italy
^2^ UOC Fisica per le Scienze della Vita, Fondazione Policlinico Universitario "A. Gemelli" IRCCS,
00168 Rome, Italy

Corresponding author: Michele Maria De Giulio, michelemaria.degiulio@unicatt.it

## Abstract

Dementia EEG benchmarks are judged by a single test score. We asked what that score measures on
CAUEEG, a public resting-state EEG benchmark for normal cognition, mild
cognitive impairment (MCI) and dementia. We froze an analysis plan in a public version-control tag,
developed all models on the training and validation splits, rehearsed the full evaluation, and then
opened the official test split and an external cohort (OpenNeuro ds004504) once. Five classifiers,
from logistic regression to EEGNet, were scored on three tasks. In the official test split, recordings of persons who also appear in
training scored higher than recordings of new persons (primary hypothesis, three classes: +0.12 AUC;
MCI vs normal: +0.19 to +0.24 for the four feature-based classifiers), while an age-only model showed
no such gap. The official score was inflated by at most 0.06. On a second public release of the same persons (ds006036), models recognised
individuals even when diagnostic labels were permuted. For MCI, no EEG-only model exceeded age alone
(AUC 0.73–0.75 vs 0.81), and removing the age trend from the features did not change this in a post
hoc analysis on the validation split. EEG classifiers trained on ds004504 transferred to CAUEEG (AUC 0.80–0.92); in the other
direction three of five models met the pre-specified transfer criterion. An age rule did not transfer
in either direction. Validation and test splits gave consistently different AUCs. We release the
protocol as open-source code and recommend reporting person-level splits, an age-only baseline and
external transfer alongside benchmark scores.

**Keywords:** EEG; dementia; mild cognitive impairment; data leakage; benchmark; reproducibility

## 1 Introduction

Resting-state EEG is inexpensive and non-invasive, so it is a natural candidate for screening
cognitive decline (Babiloni2020IFCN). Machine-learning studies report high accuracies for separating
normal cognition, MCI and dementia, and public benchmarks such as CAUEEG (Kim2023CAUEEG) let groups
compare models on the same data. What a benchmark score means, however, depends on how the data were
split. In clinical machine learning, information shared between training and test data repeatedly
inflates reported performance (Kapoor2023leakage; Varoquaux2018cvfailure; Roberts2021pitfalls), and
EEG adds a specific risk: a recording carries a signature of the person who produced it
(daSilvaCastanheira2021fingerprint), so a model can score well by recognising people rather than
disease (Saeb2017usecase; Brookshire2024leakage).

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
with an audit protocol in which every check and reading rule is fixed in advance and the test data
are opened once, after a rehearsal. The protocol is implemented in an open-source Python package so
that it can be applied to other EEG benchmarks.

## 2 Materials and methods

### 2.1 Audit protocol

The protocol has five stages (Fig. 1). (i) An analysis plan fixing data, models, tasks, metrics,
hypotheses and reading rules was committed and tagged in version control before any locked data were
scored. Version 1 (tag `eeg-leakage-plan-v1`, 24 November 2026) was frozen before any CAUEEG data
were analysed. Version 2 (written 26 November, tag `eeg-leakage-plan-v2`, 3 December) added models,
the age analyses and the hypotheses below, and lists which development results had already been
seen when it was written; the edits made between writing and tagging concern only how the rehearsal
and the opening are run.
Both tags are public (Sect. 2.5). (ii) All model development, including hyperparameter search and
every control analysis, used the training and validation splits only. (iii) A rehearsal ran the
complete final evaluation with the validation split in place of the test split and with the
external cohort's labels permuted, to expose errors before the locked sets were opened; it completed
without errors. (iv) The locked sets, the CAUEEG test split and ds004504 as an external test cohort,
were opened once, on 4 December 2026. The software refuses to open a locked set if the plan tag is
missing or if the set appears in a local opening log, and appends each opening to that log. (v)
After opening, EEG models were only scored. One deviation from plan version 2 occurred: the plan
required every model to be fitted before opening, but the one-feature age-only models (including the age-only transfers) were fitted afterwards, on
training data only, so they used no test information; a calibration slope, not reported here, was
also estimated after opening.

Six checks were specified in the plan (Fig. 1, A–F):

- **A. Seen versus new persons.** Within the official test split, AUC on recordings of persons who
  also appear in training was compared with AUC on recordings of new persons, using the published
  no-overlap list. The same contrast for an age-only model served as a case-mix control: if the
  recurring recordings were simply easier cases in terms of age, the age-only model should also score
  higher on them. The primary hypothesis (H1) was that this contrast is material for LightGBM with
  searched hyperparameters on the three-class task while the age-only contrast is not. We also report
  inflation, the difference between the official score and the no-overlap score.
- **B. Known-identity re-identification.** ds004504 (eyes closed) and ds006036 (eyes open, photic
  stimulation) are two public releases from the same cohort (Miltiadous2023data; ds006036). Models
  were trained on ds004504 recordings in five person-grouped folds; a person's ds006036 recording
  counts as seen when that person's ds004504 recording was in the training folds and as new
  otherwise. To test whether a seen-new gap reflects recognition of persons, diagnostic labels were
  permuted between persons 100 times, keeping class counts and giving each person the same label on
  both recordings.
- **C. Window versus recording splits.** Cross-validation on the CAUEEG training split with windows
  assigned to folds independently of their recording, compared with folds grouped by recording, with
  true labels and, for the three-class task, with labels permuted between recordings (20
  permutations).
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
(Table 1). The dementia group is clinically heterogeneous. CAUEEG provides no person identifiers;
only the published overlap lists tell which recordings belong to persons seen in training, and no
attempt was made to reconstruct identity. Data were used under the provider's academic licence; only
aggregate results leave the analysis machine. After preprocessing, the three-class task included 942
recordings in training and 118 in the test split, of which 90 belong to new persons and 28 to persons
also present in training. The binary tasks used the corresponding subsets (MCI vs normal: 697
training recordings, 87 test, 68 new; dementia vs normal: 610, 77 and 57).

**OpenNeuro.** ds004504 (Miltiadous2023data; ds004504) provides eyes-closed resting-state EEG from
persons with probable Alzheimer's disease, frontotemporal dementia and cognitively normal controls;
ds006036 provides eyes-open recordings with photic stimulation from the same cohort (ds006036). Only
Alzheimer's disease (36) and controls (29) entered the analyses (65 persons). In ds004504 age carried
no diagnostic information (cross-validated AUC of the age-only model 0.51 [0.37, 0.65]). That the
ds006036 recordings belong to the same persons was verified from the data: for 88 persons present in
both releases, the second recording's mean spectral profile was most correlated with the same
person's first recording in 87.5% of cases (chance 1.1%).

### 2.3 Features and models

From each CAUEEG recording we kept only eyes-closed time outside photic stimulation and
hyperventilation, using the event annotations distributed with the dataset (median 7.7 min per
recording); ds004504 and ds006036 recordings were used whole. Recordings were re-referenced to the
average of 19 scalp channels (10–20 system), band-pass filtered at 1–45 Hz and resampled to 200 Hz,
without artefact subspace reconstruction or ICA. They were cut into 4-s windows with 50% overlap;
windows exceeding 500 µV peak to peak on any channel were rejected, and at most 60 windows per
recording were kept (seeded random choice, identical across analyses). For each channel we computed
relative power in the delta (1–4 Hz), theta (4–8), alpha (8–13), beta (13–30) and gamma (30–45)
bands, the theta/alpha ratio and spectral entropy; for each window we added the peak alpha frequency,
the maximum of the channel-averaged power spectrum between 7 and 13 Hz (slower peaks, possible in
dementia, fall at the band edge): 134 features in all.

Five classifiers spanned a range of capacity: logistic regression with feature selection and a
searched regularisation strength; LightGBM with fixed hyperparameters (200 trees, learning rate 0.05,
15 leaves); LightGBM with searched hyperparameters and feature selection; k-nearest neighbours
(k = 5, standardised features, no selection); and EEGNet (Lawhern2018EEGNet;
Schirrmeister2017braindecode) on the same windows resampled to 100 Hz, trained with AdamW and early
stopping on 20% of the training recordings, with a recording's probability taken as the mean over
its windows (Ke2017LightGBM; Pedregosa2011sklearn; Gramfort2013MNE). For EEG-plus-age models, age was
appended as one feature column; in the models with feature selection it was therefore a candidate
feature that selection could discard, which happened for the models trained on ds004504. EEGNet
received no age.

### 2.4 Tasks and statistics

Tasks were three-class (normal, MCI, dementia; one-vs-rest macro AUC), MCI vs normal and dementia vs
normal. The unit of analysis was the recording for CAUEEG and the person for the OpenNeuro cohorts.
Because CAUEEG has no person identifiers, bootstrap resampling is over recordings; if a new person
contributed more than one recording, the CAUEEG intervals are somewhat too narrow. Intervals are 95%
percentile bootstrap intervals over 1,000 resamples (seed 0); differences within one set were
bootstrapped jointly, and intervals do not include training variability across seeds. Permutation
results are summarised by the median and the 2.5th–97.5th percentiles of the null distribution. The
plan fixed the reading rules: a difference is material if its interval excludes zero and its estimate
is at least 0.05 AUC; transfer fails if the external AUC interval includes 0.5 or the AUC drops by at
least 0.10; EEG adds to age if the interval of the EEG minus age-only difference excludes zero. The
pre-specified primary analyses were, from plan version 1, window versus recording folds (P1),
official versus no-overlap inflation (P2) and forward transfer (P3), all with logistic regression (P1 and P2 on the three-class task, P3 on dementia vs normal); and, from version 2, H1, the known-identity permutation test for
LightGBM with searched hyperparameters (H2) and the age comparison. They were not corrected for
multiplicity; all other comparisons are descriptive.

One analysis was added after the test split had been opened and is labelled post hoc. To ask whether
EEG features carry MCI information beyond normal ageing, each feature was regressed on age in the
normal recordings of the training split and replaced by its residual; logistic regression (searched),
LightGBM fixed and k-NN were then fitted on the training split and scored on the new persons of the
validation split. The test split was not used.

### 2.5 Software and use of AI tools

All analyses were run with the open-source package dementia-ml
(https://github.com/mdegiulio97/dementia-multimodal-ml; archived on Zenodo,
https://doi.org/10.5281/zenodo.24342698). The locked evaluation was generated with version 0.11.0 of
the code; version 0.12.0 (https://doi.org/10.5281/zenodo.24836933) archives it together with the
results, the plan tags and the figure scripts.

AI-based tools were used as support under the author's direction: for literature searches and for
assistance in writing parts of the analysis code. Every search result and citation was checked
against the original source, and all code was reviewed and tested by the author before use. The
study design, the interpretation of the results and the writing and revision of the manuscript are
the author's own, and the author takes full responsibility for the content of the article.

## 3 Results

### 3.1 Recurring persons score higher, and age does not explain it

H1 was supported. For LightGBM with searched hyperparameters on the three-class task, AUC on the 28
recordings of persons seen in training exceeded AUC on the 90 recordings of new persons by +0.12
[0.03, 0.20] (0.92 vs 0.80), whereas the age-only contrast was −0.04 [−0.19, 0.10] (Fig. 2). LightGBM
fixed and k-NN gave the same three-class result (+0.11 and +0.12), EEGNet +0.09 [−0.05, 0.22];
logistic regression showed no difference (0.00). For MCI vs normal (19 seen and 68 new recordings) the difference was +0.24 for both
LightGBM variants and k-NN (e.g. LightGBM fixed: 0.98 [0.90, 1.00] vs 0.73 [0.61, 0.85]; difference
+0.24 [0.11, 0.38]) and +0.19 [0.00, 0.34] for logistic regression, whose interval only just excludes
zero; for EEGNet the difference (+0.17) had an interval including zero. For dementia vs normal (20
seen recordings), AUC on seen persons was at ceiling (1.00, with a degenerate bootstrap interval) and
the differences were small (+0.02 to +0.08). The age-only model showed no advantage on the recurring
recordings in any task (MCI vs normal: −0.08 [−0.37, 0.16]). Because recurring persons are 28 of 118
test recordings, the official score exceeded the no-overlap score by at most 0.06 (MCI vs normal,
LightGBM fixed: +0.06 [0.02, 0.12]) and by at most 0.02 for dementia vs normal. For the primary
comparison P2 (logistic regression, three classes) the inflation was 0.01 [−0.02, 0.04], not
material.

### 3.2 Models recognise persons across recordings

In the ds004504 → ds006036 design, AUC on seen persons exceeded AUC on new persons by +0.14
[0.06, 0.24] for LightGBM fixed, +0.13 [0.05, 0.22] for k-NN and +0.13 [0.04, 0.23] for EEGNet
(Fig. 3); LightGBM with searched hyperparameters gave +0.12 and logistic regression +0.03. When diagnostic labels were permuted between persons, AUC on new persons fell to chance
while AUC on seen persons stayed high, and the seen-new gap became larger than with true labels
(medians 0.37–0.51; positive in 100% of permutations for each of the three permuted models,
logistic regression, LightGBM searched and k-NN; H2, defined for LightGBM searched, held). With no
diagnostic signal left to learn, the remaining gap is most plausibly explained by recognition of the
person. The two releases differ in recording condition (eyes closed against eyes open with photic
stimulation), which makes this a conservative test of recognition.

### 3.3 Window splits inflate performance even without signal

On the CAUEEG training split, the primary comparison P1 showed no inflation for logistic regression
(window minus recording folds −0.006 [−0.015, 0.004], three classes), whereas LightGBM with searched
hyperparameters gained 0.13 (three-class) and k-NN 0.17 (three-class), 0.18 (MCI vs normal) and 0.08
(dementia vs normal) (Fig. 4). With labels
permuted between recordings (three-class), window-level cross-validation still produced median AUCs
of 0.60 (logistic regression), 0.74 (LightGBM fixed) and 0.87 (k-NN), whereas recording-level
cross-validation stayed at chance (0.49–0.50). In the three-class task EEGNet was barely affected
(+0.02).

### 3.4 EEG and age

On new persons of the test split (Fig. 5), age alone reached an AUC of 0.81 [0.70, 0.91] for MCI vs
normal and EEG alone 0.73–0.75 for the four feature-based models; the EEG minus age difference was
negative in every model (−0.06 to −0.08) but its interval included zero, so by the plan's rule EEG
did not add to age. Adding age to EEG returned the models to the level of age alone (0.81–0.85), with no material
increment. For
dementia vs normal (EEG 0.95–0.98, age 0.91) and the three-class task (0.79–0.81 against 0.76) EEG
alone scored higher than age, but again no interval of the difference excluded zero. EEG plus age
exceeded age alone for dementia vs normal in all four models (+0.075 to +0.085, intervals above zero)
and for the three-class task in two of four (+0.06 to +0.07). On the full test split, which includes
the recurring persons, EEG and age were level for MCI (0.77–0.81 against 0.79).

In the post hoc analysis on the validation split, age-residualised EEG features did not close the gap
for MCI: EEG-only AUCs were 0.52–0.66 against 0.75 for age. With raw features EEG alone was below age
in all three models, with intervals excluding zero (0.52–0.59; e.g. logistic regression −0.16
[−0.28, −0.03]), and EEG plus age did not exceed age alone (k-NN fell below it, −0.11 [−0.20, −0.002]); with residualised features EEG alone stayed below age
with intervals excluding zero for logistic regression and k-NN (−0.23 and −0.21).
For dementia vs normal and the three-class task residualisation changed the EEG-only AUCs by at most 0.05 in either direction, and no EEG minus age interval excluded zero.

### 3.5 Transfer between cohorts

Classifiers trained on ds004504 reached AUCs of 0.80–0.92 on new persons of the CAUEEG test split,
with no drop from their home performance (drops −0.02 to +0.03); every model met the transfer
criterion (Fig. 6). Classifiers trained on CAUEEG separated Alzheimer's disease from controls in
ds004504 with AUCs of 0.83–0.89 (EEGNet 0.86). Here the drop from home performance decides the
reading: both LightGBM variants (0.08 and 0.09) and EEGNet (0.05) met the criterion, while logistic
regression (0.10, the primary comparison P3) and k-NN (0.14) failed it, as did every EEG-plus-age
model (drops 0.15–0.17; LightGBM fixed, for example, scored 0.83 on ds004504 with age and 0.89
without). Age transferred in neither direction: 0.44 [0.30, 0.57] from CAUEEG to
ds004504 and 0.09 [0.02, 0.19] in the reverse direction. Since age carries no information in
ds004504, the reverse value reflects an age rule fitted to noise and should not be read as an
opposite association.

### 3.6 Validation and test splits disagree; choosing on the test split is cheap

With identical training, AUC on new persons was higher in the test split than in the validation
split for all nine task–model combinations examined (Fig. 7); the combinations share data and
models, so they are not independent observations. For MCI vs normal, validation AUCs of 0.52–0.58
contrasted with test AUCs of 0.70–0.74; for dementia vs normal, 0.80–0.86 against 0.90–0.97. The two
splits also differ in composition: 37 of 118 validation recordings belong to persons seen in
training, against 28 of 118 in the test split. Choosing the best of 40 candidate configurations by
test score instead of validation score gained little: 0.006 (three-class), 0.013 (MCI vs normal) and
0.000 (dementia vs normal), with intervals including zero.

## 4 Discussion

The CAUEEG benchmark largely holds up. The official scores are inflated only modestly by recurring
persons, EEG classifiers transfer from an independent cohort to CAUEEG, the stronger models also
transfer in the other direction, and selecting models on the test split would have bought almost
nothing. The audit still changes how its scores should be read.

Models recognise people. The pre-specified three-class contrast was material for the tree-based
models and k-NN, the advantage of recurring persons reached 0.24 AUC for MCI (19 seen recordings; [0.11, 0.38] for
LightGBM fixed), a model that sees only
age showed no such advantage, and the effect reappeared in a separate cohort where identity is known
and labels can be permuted. The CAUEEG authors' no-overlap comparison was right that the overall
score barely moves (Kim2023CAUEEG); the reason is that recurring persons are few, not that models
ignore identity. In the three-class task logistic regression showed neither a person advantage nor window inflation with true labels, whereas the tree-based models and k-NN showed both; EEGNet was intermediate. Part of the seen-person advantage may also reflect label persistence: once a person
is recognised, a model that remembers that person's diagnosis is right whenever the diagnosis did not
change, and the 21% of recurring persons whose diagnosis changed (Kim2023CAUEEG) would work against
it. On a
benchmark with more recurrence, or with repeated visits by design, the same models would report
optimistic numbers.

For MCI the relevant comparison is age. No EEG-only model exceeded age alone, and EEG plus age did
not clearly exceed it. Spectral slowing is a feature of Alzheimer's disease (Jeong2004AD) but alpha
and theta activity also change with normal ageing, including a slowing of the alpha peak
(Klimesch1999alpha; Scally2018alpha), and the normal group in CAUEEG
is ten years younger than the MCI group. Removing the age trend from the features in a post hoc
analysis did not reveal MCI information beyond age, although the validation split on which it was
run is small and harder than the test split. Studies reporting MCI results on CAUEEG should therefore
report an age-only baseline and an age-adjusted analysis. For dementia, EEG plus age improved on age,
so on this benchmark the age problem is most evident at the milder stage. An age rule also did not carry over between
cohorts: in ds004504 cases and controls do not differ in age, so a model that relies on age, as the
original CEEDNet models can (Kim2023CAUEEG), may look better on the benchmark than it would in a
cohort recruited differently. In this sense age acts as a cohort-specific shortcut
(Geirhos2020shortcut).

One split is a weak basis for a ranking. The same models scored consistently higher on the test
split than on the validation split. The splits differ in the share of recurring persons, and they may
sample a heterogeneous clinical population differently; we did not test which explanation holds.
Reporting several splits, or intervals that include split variability (Bouthillier2021variance),
would make rankings on CAUEEG more trustworthy.

Window-level splitting strongly inflated the performance of the non-linear feature-based models (LightGBM, k-NN), up to an AUC of 0.87 without any signal, as
reported before for CAUEEG and other EEG data (Kim2023CAUEEG; DelPup2025partitioning;
Brookshire2024leakage). The permutation control adds that this inflation needs no disease
information.

**Practical checklist.** For clinical EEG benchmarks we suggest: (1) split by person, and when the
benchmark does not, report seen and new persons separately; (2) report an age-only baseline (and a
sex-only baseline where sex is available) and an age-adjusted analysis of spectral features; (3)
test transfer to at least one external cohort; (4) freeze the analysis plan and open the test data
once, after a rehearsal; (5) run label-permutation controls for any split that could share
information; (6) report results on more than one split or with split-aware intervals; (7) state the
recording condition and segment selection (eyes closed or open, photic stimulation,
hyperventilation) and the artefact-rejection yield per group; (8) report diagnostic criteria and
subtypes, and medication and vigilance information where available.

**Limitations.** The external cohort is small (65 persons) and covers only Alzheimer's disease vs
normal, so transfer intervals are wide and MCI transfer is untested. CAUEEG dementia is clinically
heterogeneous, whereas ds004504 includes probable Alzheimer's disease only; transfer shows that a
shared spectral signature generalises, not that the models are specific to an aetiology. In the
known-identity design, person and recording condition change together. In CAUEEG we cannot know
which recurring persons changed diagnosis between recordings; the authors report that 21% of them
did. The seen recordings are a small, non-random subset (19–20 per binary task), and the age-only
control excludes an age-related case mix but not differences in severity or disease duration.
Medication (for example cholinesterase inhibitors, benzodiazepines or antipsychotics) and
fluctuations in vigilance, both frequent in older and cognitively impaired patients and both known to
alter spectral power, were not available; part of the group differences, and part of the person
signature, may reflect them. The 500 µV threshold removes only gross artefacts. Ocular and muscle
activity were not removed, so delta, upper-beta and gamma features, and possibly the person signature, may partly
reflect non-cerebral sources; muscle activity contaminates scalp EEG above about 20 Hz
(Whitham2007EMG). We did not report rejection yield per diagnostic group. Age was a candidate feature
rather than forced into the models. We audited one benchmark; the protocol is general, but its
findings may not be. The test data were opened once, as planned, so no analysis could be repeated on
them, and the age-adjusted analysis was therefore run on the validation split.

## 5 Conclusions

On CAUEEG, a single benchmark score hides three facts: models recognise recurring persons, age alone was not exceeded by EEG for MCI, and validation and test splits disagree. EEG classifiers nonetheless transfer
between cohorts, at least in one direction for every model and in both for the stronger ones, and an
age rule does not. A pre-registered audit with a once-opened test set, seen-versus-new contrasts, an
age-only baseline and external transfer costs little and should accompany benchmark results in
clinical EEG.

## Statements and declarations

- **Funding:** The author did not receive support from any organization for the submitted work.
- **Competing interests:** The author has no relevant financial or non-financial interests to disclose.
- **Ethics approval and consent:** This study used only de-identified data shared by the original
  studies (Kim2023CAUEEG; Miltiadous2023data). Ethical approval and participant consent were
  obtained by those studies. CAUEEG was used under the provider's academic data use agreement.
- **Data availability:** CAUEEG is available from its authors under a data use agreement;
  ds004504 and ds006036 are public on OpenNeuro. Only aggregate results are shared.
- **Code availability:** dementia-ml, https://github.com/mdegiulio97/dementia-multimodal-ml
  version 0.12.0 (https://doi.org/10.5281/zenodo.24836933), MIT licence; the analysis plans are the
  tags `eeg-leakage-plan-v1` and `eeg-leakage-plan-v2`.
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
