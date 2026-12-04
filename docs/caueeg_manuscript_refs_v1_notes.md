# Note alla bibliografia v1 (37 voci, 04/12/2026)

Verifica: CR = Crossref API (titolo e primo autore confrontati); DC = DataCite (OpenNeuro, arXiv); URL = pagina dell'editore, HTTP 200 con titolo corrispondente. Nessuna accuratezza riportata dagli studi citanti è stata estratta: prima di citarle vanno lette nei full text.

| Chiave | Cosa mostra (1 riga) | Sezione | Verifica |
|---|---|---|---|
| Kim2023CAUEEG | Dataset CAUEEG e baseline deep learning normale/MCI/demenza | Intro, Data | CR |
| DelPup2025partitioning | Lo split per soggetto contro quello per registrazione cambia molto le prestazioni EEG cross-subject | Intro, Discussion | CR |
| Miltiadous2023data | Data descriptor della coorte AD/FTD/HC (OpenNeuro ds004504) | Data | CR |
| ds004504 | Dataset OpenNeuro, v1.0.8 (il DOI senza versione NON risolve) | Data | DC |
| ds006036 | Dataset complementare a occhi aperti con fotostimolazione, AD/FTD/HC, stesso gruppo (Ntetska, Miltiadous); quanto i soggetti coincidano con ds004504 NON risulta dai metadati: va controllato sul README/participants | Data | DC |
| Lawhern2018EEGNet | Architettura EEGNet | Protocol | CR |
| Schirrmeister2017braindecode | ConvNet per EEG (shallow/deep, base di braindecode) | Protocol | CR |
| Ke2017LightGBM | LightGBM | Protocol | URL (NeurIPS) |
| Pedregosa2011sklearn | scikit-learn | Protocol | URL (JMLR) |
| Gramfort2013MNE | MNE-Python | Protocol | CR |
| Kapoor2023leakage | Tassonomia del leakage e crisi di riproducibilità del ML nella scienza | Intro | CR |
| Varoquaux2017decoders | Insidie della cross-validation nei decoder cerebrali, linee guida | Intro, Protocol | CR |
| Varoquaux2018cvfailure | Con campioni piccoli le barre d'errore della CV sono ampie | Protocol, Discussion | CR |
| Poldrack2020prediction | Buone pratiche per affermare una capacità predittiva (leakage, CV, campione) | Intro | CR |
| Saeb2017usecase | Split per registrazione contro split per soggetto: il primo sovrastima | Intro, Protocol | CR |
| Brookshire2024leakage | Il leakage tra segmenti dello stesso soggetto gonfia il deep learning EEG traslazionale | Intro, Discussion | CR |
| Puffay2023speech | Review EEG-parlato con DNN; tratta gli split per soggetto, ma NON è un lavoro sul leakage: citare solo come esempio di campo | Discussion (facoltativa) | CR |
| Shafiezadeh2024seizure | Review sugli approcci cross-patient nella predizione delle crisi (generalizzazione fra soggetti, non leakage in senso stretto) | Discussion | CR |
| Lee2023leakageCAD | Il leakage altera la stima diagnostica di un CAD deep learning per disturbi psichiatrici (EEG) | Intro, Discussion | CR |
| Geethapriya2026ADHD | Classificazione ADHD da EEG pediatrico con valutazione per soggetto, attenta al leakage | Discussion | CR |
| daSilvaCastanheira2021fingerprint | Brevi segmenti di attività neurofisiologica bastano a identificare l'individuo | Intro, Protocol (re-identificazione) | CR |
| Geirhos2020shortcut | Il concetto di shortcut learning | Intro, Protocol (età) | CR |
| Snoek2019confounds | Come controllare i confondenti (es. età) nel decoding | Protocol | CR |
| Scally2018alpha | Rallentamento del picco alfa con l'invecchiamento sano: l'età lascia una traccia nell'EEG | Intro, Discussion | CR |
| Babiloni2020IFCN | Raccomandazioni IFCN sull'analisi dei ritmi EEG a riposo nella ricerca clinica | Intro | CR |
| Zech2018pneumonia | Generalizzazione variabile fra ospedali; il modello sfrutta il sito come confondente | Intro, Discussion | CR |
| Roberts2021pitfalls | Insidie sistematiche del ML clinico (bias, nessuna validazione esterna) | Discussion | CR |
| Steyerberg2016validation | Validazione interna, interna-esterna ed esterna | Protocol, Discussion | CR |
| Collins2024TRIPODAI | Linee guida di reporting TRIPOD+AI | Protocol | CR |
| Dwork2015holdout | Il riuso adattivo dell'holdout ne invalida la stima; base del lucchetto (lockbox) | Protocol | CR |
| Bouthillier2021variance | Le fonti di varianza (split, seed) cambiano il ranking nei benchmark | Protocol, Discussion | arXiv 2103.03098 (titolo e autori); atti MLSys non verificati via DOI |
| Wang2026ADformer | Transformer per AD da EEG; cita CAUEEG | Intro (stato dell'arte) | CR |
| Paillard2025GREEN | Architettura leggera wavelet + Riemann per biomarcatori EEG; cita CAUEEG | Intro | CR |
| Tveter2026shift | Incertezza del deep learning EEG sotto dataset shift; cita CAUEEG | Discussion | CR |
| Bomatter2025diversity | La diversità limitata dei partecipanti limita il ML su EEG (NeurIPS 2025) | Discussion | CR |
| Wang2025LEAD | **PREPRINT**: modello fondazionale EEG-AD su 2.238 soggetti; cita CAUEEG | Intro (solo contesto) | DC |
| Zare2026negcontrol | **PREPRINT**: protocollo a controlli negativi per i modelli fondazionali EEG; usa CAUEEG a livello di registrazione e trova che l'identità del dataset si decodifica al 100% | Intro, Discussion (concorrente diretto) | DC |

## Esclusi o sostituiti
- `10.18112/openneuro.ds004504` e `10.18112/openneuro.ds006036` senza versione: 404, quindi si usano i DOI con versione.
- Tentativi di DOI recuperati a memoria che risolvevano su articoli diversi: scartati, non sono nel .bib.
- Il .bib non contiene una review sull'identificazione biometrica EEG (la ricerca non ha dato un candidato abbastanza solido) né una review Babiloni dedicata solo all'AD: si può aggiungere in v2.
