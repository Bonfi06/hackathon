# FocusGuard — Contesto del progetto

> File di contesto per l'assistente AI. Descrive il progetto, le decisioni già prese, le specifiche tecniche e i vincoli.
> Va trattato come fonte di verità: le modifiche alle decisioni vanno discusse con il team prima di essere applicate.

---

## 1. In breve

**FocusGuard** è un monitor di attenzione e fatica per chi lavora o studia al PC. Una camera (il telefono collegato come webcam, per avere più risoluzione) segue occhi e testa in tempo reale, stima se l'utente è **attento**, **distratto** o **affaticato**, avvisa quando serve una pausa e a fine sessione produce un report.

- **Contesto**: progetto accademico ITS (corso AI Developer & Data Analyst), con tema richiesto ML / deep learning / reti neurali.
- **Tempo a disposizione**: circa 8 ore di sviluppo, con sviluppo fortemente assistito da AI.
- **Output finale**: prototipo funzionante + demo live da 5 minuti + metriche sperimentali.

---

## 2. Decisioni già prese

| Tema | Decisione |
|---|---|
| Linguaggio | Python 3.11 o 3.12 |
| Landmark del viso | **MediaPipe Tasks API — `FaceLandmarker`** (478 landmark, di cui 10 dell'iride, più blendshapes e matrice di trasformazione del viso) |
| Camera | Telefono collegato come webcam (Collegamento al telefono su Windows, Continuity Camera su Mac, oppure DroidCam / Camo / Iriun). La webcam integrata resta come ripiego |
| Interfaccia live | **Finestra OpenCV** con overlay e grafici: robusta e a bassa latenza |
| Dashboard / report | **Streamlit**, usata per il report di sessione e le metriche, non per il video live |
| Modello | Baseline a soglie **contro** modello addestrato su serie temporali (1D-CNN o GRU in PyTorch) |
| Classi | `attento` (0), `distratto` (1), `affaticato` (2) |
| Privacy | Il video **non viene mai salvato su disco**. Si salvano solo le feature numeriche per frame. Tutto resta in locale |

### ⚠️ Attenzione: API di MediaPipe

- Nelle versioni recenti di `mediapipe` (0.10.31 e successive) il modulo legacy **`mediapipe.solutions` non esiste più**, quindi `mp.solutions.face_mesh` e `mp.solutions.drawing_utils` **non funzionano**.
- Va usata **solo** la Tasks API: `mediapipe.tasks.python.vision.FaceLandmarker`.
- I landmark si disegnano a mano con `cv2.circle` / `cv2.line`.
- Usare `running_mode=VIDEO` con `detect_for_video(mp_image, timestamp_ms)` (chiamata sincrona, più semplice di `LIVE_STREAM` con callback). I timestamp devono essere strettamente crescenti.
- Opzioni da attivare: `output_face_blendshapes=True`, `output_facial_transformation_matrixes=True`, `num_faces=1`.
- File del modello (da scaricare una volta in `models/`):
  `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`

---

## 3. Architettura

```
Camera (telefono) ──► capture ──► FaceLandmarker ──► features per frame ──┬──► baseline a soglie ──┐
                                                                         │                       ├──► stato + avvisi ──► finestra live
                                                                         └──► finestra temporale ──► modello DL ──┘
                                                                                                        │
                                                       feature salvate (CSV/Parquet) ◄──────────────────┘──► report Streamlit
```

### Struttura del repository

```
focusguard/
├── README.md
├── requirements.txt
├── config.yaml                # soglie, indice della camera, dimensione delle finestre, ecc.
├── models/                    # face_landmarker.task + checkpoint del modello (gitignored)
├── data/                      # sessioni registrate: solo feature, mai video (gitignored)
├── src/
│   ├── capture.py             # apertura della camera, scelta della sorgente, risoluzione, FPS
│   ├── landmarks.py           # wrapper di FaceLandmarker (modalità VIDEO)
│   ├── features.py            # EAR, MAR, posa della testa, sguardo, blendshapes → dict per frame
│   ├── temporal.py            # buffer scorrevoli: PERCLOS, ammiccamenti/min, % sguardo fuori schermo
│   ├── rules.py               # baseline a soglie → stato
│   ├── record.py              # registrazione del dataset con etichettatura live da tastiera
│   ├── dataset.py             # creazione delle finestre e split leave-one-person-out
│   ├── model.py               # 1D-CNN / GRU
│   ├── train.py
│   ├── evaluate.py            # F1, matrice di confusione, baseline vs modello
│   └── live.py                # demo live: overlay, grafici, stato, avvisi
└── app/
    └── report.py              # dashboard Streamlit: report di sessione e metriche
```

---

## 4. Specifiche dei segnali (per frame)

Tutte le coordinate sono quelle normalizzate di MediaPipe, convertite in pixel quando servono le distanze.

### EAR — Eye Aspect Ratio (ammiccamenti, chiusura degli occhi)
`EAR = (|p2−p6| + |p3−p5|) / (2·|p1−p4|)`

Indici dei landmark MediaPipe (ordine p1..p6):
- Occhio A: `[33, 160, 158, 133, 153, 144]`
- Occhio B: `[362, 385, 387, 263, 373, 380]`

Si usa la media dei due occhi. In alternativa o in aggiunta, le blendshapes `eyeBlinkLeft` / `eyeBlinkRight` (0–1).

### MAR — Mouth Aspect Ratio (sbadigli)
Labbro interno superiore `13`, inferiore `14`, angoli della bocca `78` e `308`: `MAR = |13−14| / |78−308|`.
In alternativa, la blendshape `jawOpen`.

### Posa della testa (yaw, pitch, roll)
Si ricava dalla `facial_transformation_matrixes` restituita da FaceLandmarker (matrice 4×4 → angoli di Eulero). Non serve `solvePnP`.

### Sguardo fuori dallo schermo (senza calibrazione)
- Iride: landmark `468–472` e `473–477` (il primo punto di ciascun gruppo è il centro).
- Posizione orizzontale dell'iride rispetto agli angoli dell'occhio: `(iris_x − corner_in_x) / (corner_out_x − corner_in_x)`. Lo stesso vale in verticale rispetto alle palpebre.
- In alternativa, le blendshapes `eyeLookOut*`, `eyeLookIn*`, `eyeLookUp*`, `eyeLookDown*`.
- `off_screen = True` se |yaw| o |pitch| superano la soglia, **oppure** se l'iride è spostata oltre la soglia.
- Niente calibrazione: deve funzionare subito anche su un volontario.

### Volto assente
Se non viene rilevato nessun volto, si imposta `face_present = False`. Oltre qualche secondo conta come `distratto`.

---

## 5. Segnali temporali (finestre scorrevoli)

| Segnale | Definizione | Finestra |
|---|---|---|
| Ammiccamento | EAR sotto la soglia di chiusura per 2–7 frame consecutivi | evento |
| Chiusura prolungata | EAR sotto la soglia per più di ~0,5 s | evento |
| Ammiccamenti/min | numero di ammiccamenti nella finestra | 60 s |
| PERCLOS | % di frame con occhi chiusi (EAR < soglia) | 60 s |
| % fuori schermo | % di frame con `off_screen` o senza volto | 10 s |
| Sbadigli | MAR sopra la soglia per più di ~1,5 s | evento |
| Calo della testa | pitch verso il basso persistente | 5 s |

### Calibrazione personale automatica (solo per l'EAR)
Nei primi ~10 s di sessione si misura l'EAR a occhi aperti (mediana) e si fissa `soglia_chiusura = 0,7 × EAR_base`. È rapida e la si può fare anche sul volontario durante la demo.

---

## 6. Baseline a soglie (`rules.py`)

Valori **iniziali, da tarare** sui dati raccolti (vanno messi in `config.yaml`):

- **distratto** se % fuori schermo (10 s) > 50% **oppure** volto assente da più di 3 s
- **affaticato** se PERCLOS (60 s) > 15% **oppure** chiusura prolungata recente **oppure** almeno 2 sbadigli negli ultimi 2 minuti
- **attento** negli altri casi
- **Isteresi**: per cambiare stato, la condizione deve persistere per almeno 2 s (evita lo sfarfallio dell'etichetta)

---

## 7. Dataset (`record.py`)

- **Etichettatura live da tastiera**: durante la registrazione si preme `1` / `2` / `3` per impostare la classe corrente (attento / distratto / affaticato) e `0` per "non etichettato / scarta". Niente etichettatura a posteriori.
- **Protocollo per partecipante** (~6–8 min): lettura di un testo a schermo (attento) → uso del telefono, sguardo altrove, voltarsi (distratto) → fatica simulata: ammiccamenti lenti, occhi socchiusi, sbadigli, testa che cala (affaticato). Ripetere in ordine diverso.
- **Partecipanti**: i membri del team, più chiunque dia il **consenso esplicito**. Almeno 3–4 persone, per poter fare leave-one-person-out.
- **Formato**: un CSV o Parquet per sessione con `timestamp, participant_id, session_id, label, <feature per frame>`. Mai immagini.

---

## 8. Modello (`model.py`, `train.py`)

- **Input**: finestre di 3 s (a ~15 fps ≈ 45 step) di feature per frame normalizzate (EAR, MAR, yaw, pitch, roll, posizione dell'iride x/y, blendshapes selezionate, face_present). Passo di 0,5 s.
- **Etichetta della finestra**: la classe maggioritaria. Le finestre con più del 20% di frame "scarta" vengono escluse.
- **Architetture**:
  1. Baseline ML intermedia: statistiche per finestra (media, deviazione standard, minimo, massimo) + RandomForest
  2. **1D-CNN** (2–3 blocchi conv + global pooling + fully connected) **oppure GRU** (1–2 layer)
- **Addestramento**: CrossEntropy con pesi di classe, Adam, early stopping. Pochi minuti su CPU.
- **Split**: **leave-one-person-out**. È obbligatorio: senza, i numeri sono gonfiati.
- **Inferenza live**: si applica la stessa isteresi della baseline.

---

## 9. Valutazione (`evaluate.py`)

- Confronto **baseline a soglie vs RandomForest vs 1D-CNN/GRU**: accuracy, F1 macro, matrice di confusione.
- Risultati per persona lasciata fuori, più la media.
- Raccogliere **almeno un caso di errore** da mostrare e spiegare nella demo.
- Opzionale: la stessa persona registrata a inizio e a fine giornata, con il PERCLOS a confronto. È un'evidenza indicativa, non un risultato definitivo.

---

## 10. Demo live (`live.py`) — cosa deve mostrare

- Video con overlay: contorni degli occhi, centri dell'iride, valori di EAR / MAR / yaw / pitch
- Grafico scorrevole dell'EAR (ultimi ~10 s) e contatore degli ammiccamenti
- Indicatore sguardo dentro / fuori schermo
- Stato corrente in grande, colorato (verde / giallo / rosso), con timeline degli stati
- Avviso di pausa (banner a schermo)
- Tasti: `b` = baseline / `m` = modello (switch live), `c` = ricalibra l'EAR, `s` = sorgente video, `q` = esci e salva le feature della sessione per il report

### Copione della demo (5 minuti)
1. **0:00–0:30** — Il problema (una slide)
2. **0:30–1:30** — Segnali grezzi live: ammicco → la curva dell'EAR scende; guardo il telefono → indicatore rosso
3. **1:30–3:00** — Scenario recitato e annunciato: attento → distratto → affaticato (con avviso di pausa)
4. **3:00–3:45** — Volontario dal pubblico, senza calibrazione (solo i 10 s automatici dell'EAR)
5. **3:45–4:30** — Metriche: baseline vs modello in leave-one-person-out, più un caso di errore spiegato
6. **4:30–5:00** — Report di sessione, limiti e sviluppi futuri

Preparare un **video di backup** della demo nel caso la camera del telefono dia problemi.

---

## 11. Piano di lavoro (8 ore)

| Ora | Obiettivo | Criterio di "fatto" |
|---|---|---|
| 0–1 | `capture` + `landmarks` + overlay | Occhi e iride disegnati live dalla camera del telefono |
| 1–2 | `features` + `temporal` + grafico EAR | Ammiccamenti contati correttamente; indicatore fuori schermo funzionante |
| 2–3 | `rules` + stato live con isteresi | I 3 stati cambiano in modo credibile recitando |
| 3–4,5 | `record` + raccolta dati (3–4 persone) | Almeno 20–30 min di dati etichettati |
| 4,5–5,5 | `dataset` + `model` + `train` + `evaluate` | Tabella baseline vs modello in leave-one-person-out |
| 5,5–6,5 | Modello integrato in `live` + `report` Streamlit | Switch `b`/`m` live; report di sessione generato |
| 6,5–8 | Taratura, video di backup, slide, prove della demo | Demo provata almeno 2 volte con il cronometro |

Con più persone si può parallelizzare: **A** segnali e demo live · **B** dataset, modello e valutazione · **C** report, slide e video di backup.

**Regola d'oro**: si va avanti sempre da qualcosa che funziona. Se il modello DL non è pronto entro l'ora 6, la demo usa la baseline e il modello compare solo nelle metriche.

---

## 12. Dipendenze (`requirements.txt`)

```
mediapipe
opencv-python
numpy
pandas
pyarrow
scikit-learn
torch
streamlit
matplotlib
pyyaml
```

---

## 13. Convenzioni per l'assistente AI

- Il codice va scritto in **inglese** (nomi, docstring); commenti brevi ammessi in italiano. Le risposte al team in **italiano**.
- Consegnare **file completi ed eseguibili**, non frammenti, indicando il percorso del file nel repo.
- Rispettare la struttura del repo e le decisioni della sezione 2. Se una decisione va cambiata, dirlo prima di farlo.
- **Mai usare `mediapipe.solutions`** (vedi sezione 2).
- Tutte le soglie e i parametri vanno in `config.yaml`, non scritti direttamente nel codice.
- Priorità: **demo funzionante > completezza**. Segnalare quando una proposta rischia di sforare il tempo disponibile.
- Niente nuove dipendenze senza motivo esplicito.
- Ogni modulo `src/` deve avere un piccolo `if __name__ == "__main__":` che lo testa da solo (es. `python -m src.features` apre la camera e stampa le feature).
- Il video non va mai scritto su disco, nemmeno temporaneamente.
