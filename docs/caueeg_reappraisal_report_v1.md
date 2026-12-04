# Rivalutazione del benchmark CAUEEG: report v1 (04/12/2026)

Branch `feat/eeg-leakage-multicohort`, piano `docs/analysis_plan_eeg_leakage_v2.md` (tag
`eeg-leakage-plan-v2` su `f5fc71c`, solo locale). Dati: CAUEEG (Kim, Youn & Paik 2023,
doi:10.1016/j.neuroimage.2023.120054), OpenNeuro ds004504 e ds006036. In git solo aggregati.

## Cosa è stato fatto

| Passo | Quando | Esito | File |
|---|---|---|---|
| Persone ripetute ds004504 → ds006036, 100 permutazioni | 03/12 11:00–17:42 | ✓ | `results/open/eeg_repeat_v2.json` |
| Sviluppo CAUEEG (finestre/registrazioni, validazione, età, 20 permutazioni) | 03/12 17:42–19:26 | ✓ | `results/caueeg/leakage_dev_v2_aggregate.json` |
| Prova generale (validazione al posto del test, ds004504 a etichette permutate) | 04/12 08:41–09:25 | ✓ 0 errori | `results/caueeg/final_rehearsal_aggregate.json` |
| Apertura unica: test CAUEEG + ds004504 esterno | 04/12 10:03–10:44 | ✓ 0 errori | `results/caueeg/final_aggregate.json` |
| Figure e indice | 04/12 | ✓ | `figures/caueeg/`, `docs/FIGURES.md` |
| Risultati | 04/12 | ✓ | `docs/RESULTS.md`, sezione CAUEEG |

Controllo anti-ADNI passato su tutti gli aggregati. Commit solo locali, nessun push.

## Risultati in breve

- **Persone ripetute.** Nel test CAUEEG le persone già viste in training hanno AUC più alta: MCI
  contro normali +0,17/+0,24 ✓, tre classi fino a +0,12 ✓, demenza +0,02/+0,08 (tetto) ⚠. Il
  controllo con la sola età non mostra differenze, quindi non è un effetto di casistica ✓. Su
  ds004504 → ds006036 lo scarto è +0,13/+0,14 e con le etichette permutate è più grande
  (0,37–0,51): è riconoscimento della persona ✓. Il punteggio ufficiale è gonfiato di poco
  (+0,01/+0,06) perché le persone ripetute sono circa un quarto del test ⚠.
- **Divisione per finestre.** Gonfia k-NN di +0,08/+0,18 e con etichette permutate dà AUC fino a
  0,87 ✓.
- **Età.** Per l'MCI l'EEG da solo non supera l'età (0,73–0,75 contro 0,81) ⚠; per demenza e tre
  classi EEG più età supera l'età (+0,06/+0,085) ✓.
- **Validità esterna.** L'EEG si trasferisce fra coorti (AUC 0,80–0,92 nei due versi) ✓; l'età
  no (0,44 e 0,09, relazione con la diagnosi opposta nelle due coorti) ✗.
- **Scelta del modello sul test.** Ottimismo 0,00–0,01 ✓.

## Punti aperti

1. ⚠ **Validazione e test non concordano.** Sulle persone nuove il test è più facile in tutte e
   nove le celle (MCI: 0,52–0,58 contro 0,70–0,74), con lo stesso training. La lettura di
   sviluppo «MCI quasi al caso sulle persone nuove» non regge: va tolta dal messaggio e la
   variabilità fra split va discussa.
2. ⚠ **Provenienza.** `dataset_version` è uguale per ds004504 e ds006036: probabilmente legge la
   versione sbagliata. Da correggere con un test; i numeri non cambiano.
3. ⚠ **Età con la ricerca degli iperparametri.** SelectKBest può scartare l'età (su ds004504 lo
   fa): nel manoscritto «EEG + età» va descritto come età candidata, non imposta.
4. **Avanzamento.** Le permutazioni non stampano lo stato e non salvano risultati intermedi: da
   aggiungere prima di altri run lunghi.
5. **Push** del branch e del tag: solo con l'ok di Michele.

## Decisioni prese durante il lavoro (Ruling)

1. Braccio EEGNet finestre/registrazioni solo sulle tre classi (come nel piano v1) — costo se
   sbagliato: circa 2,5 h di calcolo per aggiungere i compiti binari.
2. Nel piano v2 i conteggi reali delle sovrapposizioni (37 registrazioni di validazione, non 3) —
   nessun costo, numeri letti dagli aggregati.
3. Aggiunto il contrasto con la sola età come controllo della casistica — costo: una statistica
   secondaria in più.
4. Durante i task, test di `tests/eeg` e `tests/eval` invece della suite completa; suite completa
   prima della revisione finale (257 passati) — costo: una regressione fuori da eeg/eval scoperta
   più tardi.
5. EEGNet con un proprio ciclo di addestramento sul magazzino delle finestre (evita ~1,4 GB per
   fit) — costo: due cicli da tenere allineati.
6. `final.py` scritto prima dei suoi test (deviazione dal TDD); i test sono falliti per motivi
   reali e ogni correzione è stata fatta test-first — costo: un percorso non coperto, mitigato
   dalla revisione e dalla prova generale.
7. Candidati per la scelta sul test e validazione incrociata del trasferimento inverso addestrati
   prima dell'apertura — nessun costo sui risultati.
8. Le regressioni logistiche sulla sola età si addestrano dopo l'apertura (deterministiche) —
   rischio di crash dopo l'apertura, mitigato dalla prova generale (nessun errore).
9. Sottoinsiemi con una classe sola → «non stimabile» invece di errore — nessun costo.
10. Controllo dei seriali nei test con la forma tra virgolette — costo: un seriale numerico
    sfuggirebbe (non ce ne sono).
11. Nella prova generale il trasferimento in avanti usa solo il training senza sovrapposizioni —
    i numeri della prova non sono confrontabili con quelli finali (non devono esserlo).
12. Due test nuovi corretti dopo il primo fallimento per errori di costruzione, senza indebolire
    le asserzioni — nessun costo.
13. Testo del piano v2 aggiornato prima del tag (prova generale, regola delle classi,
    popolazione di H2, controlli preliminari) — letto da Michele prima dell'«ok tag».
14. «EEG» = «EEG + età» nel trasferimento inverso non è un errore: SelectKBest scarta l'età su
    ds004504 (senza ricerca l'età cambia le predizioni fino a 0,85) — codice invariato, prova non
    ripetuta.

## Punti minori rimandati

M1 memoria di picco delle finestre circa 2× float32; M2 `setdefault` per l'età nel trasferimento
inverso; M3 la docstring dovrebbe elencare tutti i fit a una feature dopo l'apertura; M4
provenienza scritta prima dell'apertura; M5 due intervalli per l'AUC delle sole sovrapposizioni e
`n_boot_valid`; M6 EEGNet con perdita di validazione tutta NaN; M7 messaggio sui NaN in
`age_probs`; M8 test d'identità sull'inizio delle finestre.
