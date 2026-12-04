# CAUEEG: lavori correlati per il posizionamento del manoscritto (v1, 04/12/2026)

Regole seguite: testi completi letti (non solo abstract), ogni numero con la sua posizione nella fonte; dove un dato manca lo dico. Le versioni lette sono indicate per ogni fonte: **le preprint possono differire dalla versione pubblicata**.

## Fonti lette

| Fonte | Identificativo | Versione letta |
|---|---|---|
| Kim, Youn & Paik 2023 (CAUEEG originale) | doi:10.1016/j.neuroimage.2023.120054 | testo completo ScienceDirect (via API Elsevier). **Non ho trovato una versione arXiv** (ricerche arXiv per titolo, autore e "CAUEEG" senza risultati) |
| Zare 2026 | arXiv:2607.24519 | v3, 13/08/2026 |
| ADformer (Wang et al.) | arXiv:2409.00032; DOI JBHI 10.1109/jbhi.2026.3757614 (da Crossref) | arXiv v3 (header "IEEE Journal of Biomedical and Health Informatics") |
| GREEN (Paillard, Hipp, Engemann) | doi:10.1016/j.patter.2025.101182 (Patterns 2025); preprint doi:10.1101/2024.05.14.594142 | testo completo Patterns da Europe PMC (PMC11963017) + bioRxiv del 03/06/2024 |
| Tveter et al. | doi:10.1016/j.artmed.2026.103374 (AIM 2026); preprint doi:10.1101/2025.07.09.663220 | **solo bioRxiv (12/07/2025)**; la versione AIM non è in Europe PMC e non l'ho letta |
| LEAD (Wang et al.) | arXiv:2502.01678 | v5 (e controllo su v1) |
| Del Pup et al. 2025 | arXiv:2505.13021 | v1, 19/05/2025 (preprint; la versione pubblicata non è stata letta) |

---

## 1. Lavoro originale CAUEEG (Kim, Youn & Paik 2023)

**Come è costruito lo split (Sez. 2.3.1 CAUEEG-Dementia).** "The gathered 1187 data were randomly shuffled and then divided as training, validation, and test sets by class about 8:1:1 ratios." Tabella 3a: train 950, validation 119, test 118 (normale 367/46/46, MCI 334/42/41, demenza 249/31/31).

**Gli autori dichiarano esplicitamente che le persone ricorrono fra gli split** (Sez. 2.3.1): "Some EEG recordings acquired from the same person on different dates flowed into different sets through this process. The number of subjects coexisting in the training and test sets was 28. These subjects caused the 39 and 28 EEG recordings with patient overlap in the training and test sets, respectively, which amount to 39/950 ≈ 4.11% of the training data and 28/118 ≈ 23.73% of the test data." Intervalli fra registrazioni min/media/mediana/max 10/370/178/1425 giorni; per 6/28 ≈ 21.43% dei soggetti la diagnosi cambia; 3 sovrapposizioni validation–test, una con diagnosi cambiata. Subito dopo, nella stessa sezione, rivendicano come vantaggio che "an individual EEG recording belongs to only one of the training, validation, and test splits, i.e., there is no overlap": è l'unità **registrazione**, non la persona, a essere disgiunta.

CAUEEG-Abnormal (Sez. 2.3.2): "We also treated the individual EEG recordings independently regardless of whether the same person recorded them." 27 soggetti condivisi train–test; 39/1107 ≈ 3.52% del train e 27/136 ≈ 19.85% del test; 6/27 ≈ 22.22% con diagnosi diversa.

**Motivazione e versione "no-overlap" (Sez. 2.4).** Gli autori giustificano la sovrapposizione col fatto che "about 21–22% of the overlaps experienced changes in diagnosis" e che questo renderebbe il compito "more practical"; offrono versioni *no-overlap* "constructed by excluding all test and validation data with patient overlap with the training set", con lo stesso training set.

**Risultati per compito.**
- Metrica primaria: accuratezza (Sez. 2.4).
- CAUEEG-Dementia, test (Tabella 4): k-NN (K=5) 36.80%; Random Forests 46.62%; Linear SVM 52.33%; Ieracitano-CNN 54.27%; miglior modello singolo CEEDNet 2D-VGG-19 con TTA 70.18%; CEEDNet 1D-ResNet-18 con TTA 68.75%; **CEEDNet Ensemble 74.66%**.
- CAUEEG-Abnormal, test (Tabella 5): CEEDNet Ensemble con TTA 79.16% (dato ripetuto in Tabella 7).
- **Full vs no-overlap (Tabella 7, Sez. 4.5)**, modelli rivalutati "without modification or retraining": Dementia – Linear SVM 52.33% → 53.50% (+1.17), CEEDNet 74.66% → 76.66% (+2.00); Abnormal – Linear SVM 68.00% → 66.02% (−1.98), CEEDNet 79.16% → 75.77% (−3.39). Dettagli per classe in Tabelle B.4–B.5. **Solo accuratezza, nessun intervallo di confidenza, nessun controllo per età, nessun confronto visti/nuovi dentro lo stesso test.**
- **Split per finestre ("epoch-based classification", Sez. 4.4, Tabella 6):** segmenti di 30 s mescolati 8:1:1 (24417/3052/3052); CEEDNet 1D-VGG-19 99.47% di test; Ieracitano-CNN 72.92% (contro 54.27% della Tabella 4). Gli autori scrivono che "all CEEDNet models show extreme performance gaps between Tables 4 and 6".
- **Età:** CEEDNet usa l'età come ingresso (Tabella B.1, voce "Age signal usage type": age-conv / age-fc per ogni modello). Non ho trovato una baseline solo-età né un'analisi dell'età come confondente.
- AUROC: le curve ROC sono raccomandate (Sez. 2.4); non ho estratto valori di AUROC numerici dal testo.

---

## 2. Zare 2026 (arXiv:2607.24519 v3)

**Protocollo.** Cinque encoder pre-addestrati congelati (LaBraM, EEGMamba, CBraMod, REVE, BIOT) con probe lineari (Abstract; Sez. 1.1). Suite di quattro controlli negativi mirati (Sez. 3.6): (i) comparatori handcrafted più forti (semplice → potenziato); (ii) inizializzazione completamente casuale, abbinata; (iii) permutazione delle etichette; (iv) adattamento con etichette mescolate (solo REVE). Controlli di identità del dataset (Sez. 4.4): appartenenza al dataset decodificabile.

**Dataset (Tabella 2).** CHB-MIT (23 soggetti), TUH TUAB (253), ds004504 (AD vs HC 65 / AD vs FTD 59 soggetti), Sleep-EDF (14), **CAUEEG come "external-cohort stress test"** (1.187 registrazioni), ds003490 (50 soggetti) solo per il controllo d'identità. **ds006036 non compare.**

**Unità di split.** LOSO o 5-fold raggruppato per soggetto dove esistono identificativi; **CAUEEG: fold a livello di registrazione** (Abstract; Fig. 1; Sez. 3.2). Motivazione (nota alla Tabella 2): "CAUEEG reports 1,155 patients in the full release but exposes no patient identifier; the analysed unit and tabulated count are recordings." Per CAUEEG le finestre di 4 s sono mediate per registrazione prima dell'assegnazione ai fold (Sez. 3.3).

**Sovrapposizione di persone nello split ufficiale.** Trattata solo come *sensitivity* (Sez. 4.5): usano il file `dementia-no-overlap.json` del repository, che "removes 65 of 237 held-out recordings while leaving the training split fixed"; sul sottoinsieme no-overlap (n=172) LogReg classica 0.7165 (bootstrap per registrazione, IC95% [0.6560, 0.7753]) contro REVE 0.5653 ([0.5083, 0.6250]). Scrivono che il divario classico–REVE è "about five percentage points larger" con sovrapposizione, "so overlap may inflate the observed gap", e che "general patient identifiers are unavailable, and repeat recordings wholly within training remain unquantified". **Non confrontano persone viste vs nuove dentro il test, non hanno controllo solo-età, non quantificano l'effetto della sovrapposizione sulla prestazione assoluta del singolo modello.**

**Età.** Zero occorrenze di "age" o "demographic" nel testo (ricerca su tutto il PDF): **né baseline solo-età né confondente.**

**Pre-registrazione / lockbox.** Nessuna occorrenza di "pre-registration", "preregistered", "lockbox". Usano il termine "prespecified" per un confronto (nota Tabella 4: "CAUEEG uses the prespecified LogReg comparison on identical folds") e dichiarano post-hoc alcune analisi (Sez. 4.2.1, 4.6). Nessuna apertura unica e bloccata del test.

**Trasferimento fra coorti.** Esplicitamente no (Sez. 3.2): "CAUEEG is therefore a within-cohort stress test in a differently constituted population, not a clinical cross-cohort transfer evaluation." Nessun addestramento su una coorte e test su un'altra.

**Finestre vs registrazioni.** Non confrontano uno split per finestre con uno per registrazioni su CAUEEG; discutono che stime per epoca e per soggetto "are not interchangeable" su ds004504 (Sez. 3.5).

**Validation vs test.** Non trovato un confronto di discordanza validation/test.

**Numeri su CAUEEG (normale/MCI/demenza, macro-AUROC, fold per registrazione).** Abstract: encoder 0.527–0.677, feature classiche semplici 0.734 (potenziate 0.736). Tabella 3 (AUROC %, media±SD fra fold, migliore fra LogReg/LDA/SVM-RBF): Classical 73.4±1.5; LaBraM 52.7±1.1; EEGMamba 53.7±1.9; CBraMod 66.9±1.9; BIOT 67.7±2.1; REVE 56.8±1.6. Abstract: REVE casuale sopra REVE pre-addestrato in un controllo a split ripetuti (0.667 vs 0.570). Appartenenza al dataset: AUROC 1.000 per ogni encoder, permutazioni 0.488–0.506 (Abstract).

**Codice.** "Earlier reproducibility materials are publicly available at https://github.com/MarziehzZare/eeg-fm-negative-controls"; la release allineata al manoscritto "will be posted at the same URL before publication" (Data and Code Availability).

### Tabella: i nostri 7 controlli vs Zare 2026

| Nostro controllo | Coperto da Zare? | Evidenza (citazione/posizione) |
|---|---|---|
| (1) Apertura unica e bloccata del test, con prova su etichette permutate | **No** (parziale solo per la permutazione) | Nessuna pre-registrazione o lockbox; la permutazione delle etichette esiste come controllo di dipendenza dalle etichette (Sez. 3.6: "Label permutation tests whether probe performance depends on the observed label structure"), non come prova generale prima di aprire il test |
| (2) Persone in train e test dello split ufficiale; visti vs nuovi; controllo solo-età | **Parziale** | Solo sensitivity con il file no-overlap (Sez. 4.5: "removes 65 of 237 held-out recordings"); dichiarano "general patient identifiers are unavailable"; nessun confronto visti/nuovi, nessun controllo per età |
| (3) Re-identificazione di identità nota ds004504 → ds006036 con permutazioni a livello di persona | **No** | ds006036 assente; il loro controllo è l'appartenenza al *dataset* (Sez. 4.4: "Dataset membership is perfectly linearly decodable"), non la re-identificazione della *persona* |
| (4) Split per finestre vs per registrazione | **No** | Non confrontato su CAUEEG; discutono solo che stime per epoca e per soggetto "are not interchangeable" (Sez. 3.5) |
| (5) Baseline solo-età; EEG vs EEG+età | **No** | Nessuna occorrenza di "age" nel testo |
| (6) Trasferimento bidirezionale CAUEEG ↔ ds004504 | **No** | Sez. 3.2: "not a clinical cross-cohort transfer evaluation" |
| (7) Discordanza validation vs test | **No** | Non trovato |

---

## 3. Lavori che usano CAUEEG come benchmark

### ADformer (Wang et al., arXiv:2409.00032 v3; IEEE JBHI 2026, doi:10.1109/jbhi.2026.3757614)
- **Compiti CAUEEG:** HC/DEM/MCI a 3 classi (Tabella II); DEM vs HC (Tabella III); HC/AD/VD (Tabella IV).
- **Split:** non quello ufficiale. "Monte Carlo cross-validation strategy with a subject-independent train/validation/test split ratio of 6:2:2", 5 seed (41–45) (Sez. V, dettagli di implementazione). **Ma per CAUEEG contano 1187 "#Subjects" (Tabella I), cioè le registrazioni**: lo split "subject-independent" su CAUEEG è di fatto per registrazione.
- **Metriche e valori ADformer (accuratezza / F1, media±SD):** 3 classi, livello campione 50.49±0.96 / 50.06±1.23, livello soggetto 60.75±1.14 / 59.20±1.57 (Tabella II); DEM vs HC (770 "soggetti"), livello soggetto 85.55±2.52 / 84.42±3.06 (Tabella III); HC/AD/VD (769 "soggetti"), livello soggetto 77.27±1.30 / 66.76±2.37 (Tabella IV).
- **Persone ripetute / età:** nessuna menzione della ricorrenza delle persone in CAUEEG (sovrapposizione discussa solo per le finestre e per un problema di ID in ADFTD/ds006036, Sez. V-A). Età citata solo come contesto epidemiologico (Introduzione) e non come baseline o confondente.
- Nota: citano ds006036 v1.1.0 e ds004504 v1.0.9, avvertendo che versioni più vecchie di ds006036 hanno "a subject ID mismatch with the resting-state sub-dataset" che "could cause information leakage".

### GREEN (Paillard, Hipp & Engemann, Patterns 2025)
- **Compito:** diagnosi a 3 classi normale/MCI/demenza ("CAU").
- **Split:** per il confronto con la letteratura "we reproduced the exact train test-splits" di Kim et al. (Sez. Metodi, baseline); legenda Figura 3A: "using the same single train-test split". Per i confronti fra varianti GREEN: Monte Carlo, 100 split, 20% test (Figura 3B; Metodi, inferenza statistica), senza indicazione di raggruppamento per persona.
- **Metrica e valore:** accuratezza, **solo in figura** (Figura 3A); nel testo nessun valore numerico (G3/G3P "outperforming the best single model presented in the original paper and matching the performance of the ensemble model"). Non ho un numero citabile.
- **Persone ripetute / età:** descrivono il dataset come "recordings from 1155 patients" (Metodi, dataset) ma **non menzionano la sovrapposizione**; l'età è un compito di regressione su TUAB, non usata come confondente su CAU.

### Tveter et al. (AIM 2026; letto il preprint bioRxiv 2025.07.09.663220)
- **Compito:** normale/MCI/demenza come addestramento in-distribution; poi test fuori distribuzione (Miltiadous, MPI, TDBRAIN).
- **Split:** **ufficiale.** Sez. 2.1.1: "The dataset is pre-divided into 80% training, 10% validation, and 10% test sets, a split adopted in this study for consistency and comparability." Descrivono il dataset come "1,176 subjects" (registrazioni chiamate soggetti).
- **Metrica e valore (Sez. 4.1):** migliori ensemble multi-run AUC 0.84±0.02, accuratezza 68.21%±2.75, "falling short of the 0.90 AUC and 74.66% accuracy reported in the original CAUEEG paper" (il valore 0.90 è attribuito da loro; non l'ho verificato nell'originale).
- **Persone ripetute:** nessuna menzione. **Età:** usata come feature d'ingresso ("Age was included as an input feature due to its clinical relevance and predictive value, and was regularized during training"), con la nota che le differenze d'età fra CAUEEG (media 71.13) e le coorti OOD esistono (Discussione). Nessuna baseline solo-età.

### LEAD (Wang et al., arXiv:2502.01678 v5)
- **CAUEEG non è usato come benchmark:** nella Tabella 2 compare come dataset di **pre-addestramento** ("Pre-train"), con "#Subjects" 1379 (= registrazioni dell'intero CAUEEG). I dataset di fine-tuning/test sono ADFSU, ADFTD, ADSZ, APAVA, CNBPM. Nessun valore su CAUEEG. Nella v1 CAUEEG non è nominato.
- Nessuna menzione di persone ripetute in CAUEEG; l'età compare come esempio di "subject features" che i modelli possono imparare al posto della malattia (v1, Introduzione).

### Del Pup et al. 2025 (arXiv:2505.13021 v1, per il confronto)
- Cinque schemi di cross-validation confrontati su tre compiti cross-subject con quattro dataset OpenNeuro (ds002778, ds003490 Parkinson; ds004504 Alzheimer; ds004362 BCI) e quattro architetture (EEGNet, ShallowConvNet, DeepConvNet, ResNet 1D); "over 100,000 trained models" (Abstract).
- Conclusioni (Abstract): importanza della CV per soggetto ("except when within-subject analyses are acceptable (e.g., BCI)") e maggiore affidabilità dei metodi annidati (N-LNSO).
- **CAUEEG non c'è** (0 occorrenze); nessuna baseline per età; nessun lockbox; nessun trasferimento fra coorti.

---

## 4. Fatti chiave per il posizionamento

1. La ricorrenza delle persone nello split ufficiale **non è una nostra scoperta**: è dichiarata dagli autori (Sez. 2.3.1: 28 soggetti, 23.73% del test), con una versione no-overlap e una tabella full vs no-overlap (Tabella 7). Il nostro contributo è *misurarne l'effetto* con persone viste vs nuove nello stesso test, con controllo solo-età e AUC per persona.
2. Anche il divario finestre vs registrazioni ha un precedente nell'originale (Tabella 6, ~99% contro 70%): da citare come conferma, non come novità.
3. Due dei quattro lavori benchmark trattano le registrazioni come soggetti (ADformer Tabella I: 1187; Tveter: 1,176; LEAD come pre-addestramento: 1379) e nessuno dei quattro menziona la ricorrenza delle persone.
4. L'età è un ingresso del modello in CEEDNet (Tabella B.1) e in Tveter, ma nessuno dei lavori letti riporta una baseline solo-età.
5. Zare non ha né età né lockbox né trasferimento fra coorti né re-identificazione della persona; tratta la sovrapposizione solo come sensitivity con il file no-overlap.

---

## 5. Cinque frasi per l'Introduzione (in inglese)

1. The CAUEEG authors themselves report that 28 persons contribute recordings to both the training and test sets of the official CAUEEG-Dementia split (23.73% of test recordings) and provide a no-overlap re-evaluation in accuracy only (Kim et al., 2023, Sec. 2.3.1 and Table 7); yet benchmarks built on CAUEEG either reuse that split (Tveter et al.) or re-split it treating each of the 1,187 recordings as a subject (ADformer), and none of them discusses the recurrence of persons.
2. Del Pup et al. (2025) showed, across five cross-validation schemes and more than 100,000 trained models on four OpenNeuro datasets, that subject-based and nested partitioning matters, but their analysis does not include CAUEEG, an age-only baseline, a locked test set, or transfer between cohorts.
3. Zare (2026) introduced targeted negative controls for clinical EEG foundation models and used CAUEEG as a within-cohort stress test, but split it by recording because "general patient identifiers are unavailable", treated person overlap only as a no-overlap sensitivity, and explicitly framed the analysis as "not a clinical cross-cohort transfer evaluation".
4. None of these studies benchmarks EEG against an age-only model, although age is an input to the original CEEDNet models (Kim et al., 2023, Table B.1) and to the Tveter et al. classifiers, so the share of reported performance attributable to age remains unknown.
5. We therefore contribute a pre-registered audit that opens the CAUEEG test set once after a rehearsal on permuted labels, contrasts seen and new persons within the official test set against an age-only control, tests known-identity re-identification across two OpenNeuro releases (ds004504 → ds006036) with person-level label permutations, and adds window- versus recording-level splits, bidirectional CAUEEG ↔ ds004504 transfer, and a validation–test discordance check, none of which is reported by Del Pup et al. (2025) or Zare (2026).
