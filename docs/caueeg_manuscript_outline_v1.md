# Manoscritto CAUEEG: scaletta v1 (04/12/2026)

Prima scelta: **Brain Topography** (Springer, Original Article, via in abbonamento a costo zero).
In caso di rifiuto: **Journal of Neuroscience Methods** (Elsevier, Research article).
Il testo resta neutro, così da passare all'una o all'altra rivista cambiando solo il formato e la cover letter.

## Regole delle due riviste (pagine ufficiali lette il 04/12/2026)

| | Brain Topography (Original Article) | J Neurosci Methods (Research Article) |
|---|---|---|
| Lunghezza | nessun limite di parole né di figure/tabelle; Introduzione e Discussione da tenere brevi | nessun limite indicato per i Research Article |
| Sezioni | Introduction, Materials and Methods, Results, Discussion (sottotitoli ammessi), Acknowledgements, References, Tables, Figure legends, Appendices | sezioni numerate (1, 1.1, 1.1.1); ringraziamenti prima dei riferimenti; contributi CRediT |
| Abstract | 150–250 parole, senza riferimenti né abbreviazioni non definite | ≤ 250 parole: scopo, procedure, risultati principali, conclusioni, aspetti nuovi |
| Parole chiave | 4–6 | 1–7, di una parola sola |
| Altro richiesto | — | 3–5 highlights da ≤ 85 caratteri (file separato); graphical abstract consigliato |
| Riferimenti | autore-anno, ordine alfabetico, DOI come link completo | stile libero ma coerente |
| Formato | Word (.docx) o LaTeX con template Springer; massimo 3 livelli di titoli; figure a colori gratis online | Word o LaTeX |
| Dichiarazioni | "Statements and Declarations": conflitti, finanziamenti, etica, consenso, disponibilità di dati e codice, contributi | dichiarazione dei conflitti con il tool Elsevier; finanziamenti; sezione dedicata sull'IA generativa prima dei riferimenti |
| Uso di LLM | va documentato nei Metodi; il solo copy editing non si dichiara | dichiarazione obbligatoria se usata l'IA; gli strumenti di sola grammatica sono esclusi |
| Preprint | — | ammesso, non conta come pubblicazione precedente |
| Scope | i lavori su metodi o applicazioni cliniche vanno indirizzati a C. Michel (Editor-in-Chief) | rianalisi di dati pubblici accettate solo con «rigorous benchmarking or comparison of methods» o innovazione metodologica: il nostro caso, ma va detto esplicitamente nella cover letter |

**Conseguenza per la struttura:** in Brain Topography il protocollo non può essere una sezione autonoma. Va dentro "Materials and Methods" come prima sottosezione ("2.1 Audit protocol"). Lo stesso ordine funziona anche per JNM.

## Titolo di lavoro

A pre-registered audit protocol for clinical EEG benchmarks: person re-identification, age
shortcuts and cross-cohort transfer in CAUEEG

## Messaggio centrale

Un singolo punteggio di benchmark non basta per giudicare un classificatore EEG clinico. Proponiamo un protocollo di controlli pre-registrati e automatizzabili, con il software aperto che lo esegue, e mostriamo su CAUEEG cosa ognuno rivela.

## Posizionamento rispetto al lavoro più vicino

Del Pup et al. 2025 (Comput Biol Med 196:110608, doi:10.1016/j.compbiomed.2025.110608, PMID 40602315) confrontano cinque schemi di partizionamento e validazione incrociata, con oltre 100.000 modelli deep su compiti BCI, Parkinson e Alzheimer. Concludono che servono divisioni per soggetto e schemi annidati.

**Cosa aggiungiamo noi:**
1. Il **lucchetto pre-registrato**: il test si apre una volta sola, dopo una prova generale con etichette permutate. Loro confrontano schemi di partizionamento, mentre il nostro protocollo riguarda il momento della valutazione finale.
2. Le **persone ripetute dentro lo split ufficiale** di un benchmark pubblico, controllate con la sola età. Aggiungiamo il riconoscimento della persona con identità nota (ds004504 → ds006036) e le permutazioni.
3. L'**età come scorciatoia**: è la baseline da battere per l'MCI, e il segno della sua relazione con la diagnosi si inverte fra le due coorti.
4. Il **trasferimento nei due versi** su un'altra coorte.
5. La **variabilità fra validazione e test** ufficiali, riportata come risultato.
6. **Modelli spettrali classici più EEGNet**, non solo reti profonde.

La divisione per finestre contro la divisione per registrazione è già nota (Del Pup e altri). Da noi è un controllo del protocollo, quantificato su CAUEEG, non una scoperta.

## Struttura (Original Article)

### Abstract (150–250 parole; 4–6 parole chiave per BT, 3–5 highlights in più per JNM)
Contesto (i benchmark EEG per demenza e MCI si giudicano da un solo punteggio); Metodi (protocollo, CAUEEG, ds004504/ds006036, cinque modelli, tre compiti); Risultati (i numeri chiave sotto); Conclusioni (checklist e software).

### 1. Introduzione (~700 parole)
- L'EEG a riposo come biomarcatore economico per la demenza; CAUEEG come benchmark pubblico (Kim et al. 2023, doi:10.1016/j.neuroimage.2023.120054).
- I problemi noti della valutazione: leakage per finestre e per soggetto (Del Pup 2025; altri lavori sul leakage EEG, DOI da verificare), confondenti demografici, mancanza di validazione esterna.
- La lacuna: nessun protocollo che metta insieme apertura unica, riconoscimento della persona, baseline d'età e trasferimento, applicato a un benchmark ufficiale.
- Obiettivo e contributi, in tre punti.

### 2. Materials and Methods — 2.1–2.5 protocollo (~900 parole), poi dati e modelli
- 2.1 Pre-registrazione e lucchetto: tag, registro delle aperture, separazione fra fase di sviluppo e fase di punteggio.
- 2.2 Prova generale: validazione al posto del test, coorte esterna con etichette permutate.
- 2.3 I cinque controlli: persone viste/nuove con controllo d'età; identità nota con permutazioni; finestre contro registrazioni; età sola / EEG / EEG+età; trasferimento nei due versi.
- 2.4 Statistica: AUC per persona, bootstrap, permutazioni a livello di persona.
- 2.5 Software: dementia-ml (versione, DOI Zenodo, licenza).
- Figura 1: schema del protocollo (nuova, da disegnare).

### 2.6–2.8 Dati e modelli (~500 parole)
- CAUEEG: split ufficiale, compiti, solo aggregati, licenza.
- OpenNeuro ds004504 e ds006036 (DOI dei dataset da verificare).
- 134 feature spettrali + età candidata; logistica, LightGBM fisso/con ricerca, k-NN, EEGNet.
- Nota sull'età candidata: SelectKBest può scartarla.

### 3. Risultati (~1.200 parole), uno per controllo
| Sezione | Numeri chiave | Figura esistente |
|---|---|---|
| 3.1 Persone ripetute | MCI +0,17/+0,24; tre classi fino a +0,12; nessun effetto con la sola età; ufficiale +0,01/+0,06 | `overlap_contrast_test.png` |
| 3.2 Identità nota | +0,13/+0,14; con etichette permutate 0,37–0,51 | `repeat_known_identity.png` |
| 3.3 Finestre contro registrazioni | k-NN +0,08/+0,18; fino a 0,87 senza segnale | `epoch_vs_recording.png` |
| 3.4 Età | MCI: EEG 0,73–0,75 contro età 0,81; demenza/tre classi +0,06/+0,085 | `age_increment_test.png` |
| 3.5 Trasferimento | EEG 0,80–0,92; età 0,44 e 0,09 | `transfer_test.png` |
| 3.6 Validazione contro test | test più facile in 9/9; MCI 0,52–0,58 contro 0,70–0,74 | `validation_vs_test_new_persons.png` |
| 3.7 Scelta sul test | ottimismo 0,00–0,01 | tabella |

Sei figure già pronte più lo schema; se Brain Topography pone un limite, 4.6 e 4.7 vanno nel supplemento.

### 4. Discussione (~1.000 parole)
- Il benchmark regge nel complesso, ma i modelli riconoscono le persone: l'effetto è piccolo sul punteggio ufficiale solo perché le persone ripetute sono poche.
- Per l'MCI, il confronto da riportare è con l'età.
- L'età non si trasferisce: segno opposto nelle due coorti. Rischio per chi la usa come covariata o come feature.
- Variabilità fra split: un solo punteggio non basta, conviene riportare più split o intervalli.
- **Checklist per chi usa benchmark EEG clinici** (tabella, 6–8 voci).
- Limiti: coorte esterna piccola, un solo benchmark, età candidata, solo demenza contro normali nel trasferimento, test aperto una sola volta (niente ripetizioni).

### 5. Conclusioni (~150 parole)

### Dichiarazioni
Disponibilità dei dati (CAUEEG su richiesta agli autori originali; OpenNeuro pubblici); codice (repo + DOI Zenodo; la versione va pubblicata prima dell'invio); pre-registrazione (tag del piano: va reso pubblico con il push, **serve l'ok di Michele**); etica (dati secondari anonimizzati); conflitti; uso di strumenti di IA (secondo la policy Springer); finanziamenti.

## Prima di scrivere il testo

1. ~~Istruzioni per gli autori~~ lette il 04/12.
2. Push del branch e del tag (solo con ok), così la pre-registrazione è verificabile.
3. Ricerca bibliografica mirata (leakage EEG, confondenti d'età, benchmark CAUEEG), con DOI verificati in un file `.bib` di progetto.
4. Figura 1 del protocollo.
5. Correzione di `dataset_version` nella provenienza, con un test.
