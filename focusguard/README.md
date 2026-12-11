# FocusGuard

Monitor di attenzione e fatica in tempo reale via webcam, sviluppato dal gruppo **DenBOA** (Lorenzo Massenz, Edoardo Massafra, Andrea Pighi, Pietro Bonfada) — Hackathon ITS Verona, corso AI Developer & Data Analyst.

## Cosa fa

Chi lavora o studia a lungo al PC spesso non si accorge di quando perde l'attenzione o è troppo stanco. FocusGuard analizza il flusso video di una camera frontale (iPhone collegato come webcam via DroidCam, oppure webcam integrata del portatile) e stima in tempo reale lo stato dell'utente tra **`attento`**, **`distratto`** e **`affaticato`**, mostrando i segnali a schermo e un banner **"FAI UNA PAUSA"** quando la fatica persiste.

### Pipeline tecnica

```text
Camera (telefono / webcam)
  └─► MediaPipe FaceLandmarker (Tasks API, modalità VIDEO, 478 landmark + iride + blendshapes + posa)
        └─► Feature per frame (EAR, MAR, yaw/pitch/roll, iride, blendshapes, face_present)
              ├─► Segnali temporali (PERCLOS 60 s, ammiccamenti/min, sbadigli 2 min, % fuori schermo 10 s, calo testa)
              │     └─► Baseline a soglie (rules.py) ──────────────┐
              └─► Finestre scorrevoli da 3 s (passo 0,5 s)         ├──► Isteresi 2 s ──► Stato live + avviso pausa
                    └─► 1D-CNN PyTorch (attento vs affaticato) ────┘
                                                                   └──► Feature numeriche (.parquet)
```

- **Combinazione regole + modello:** se le regole rilevano **`distratto`** (sguardo fuori schermo o volto assente, segnale geometrico diretto), vince `distratto`; altrimenti la **1D-CNN** (addestrata su finestre temporali da 3 s del dataset UTA-RLDD) decide tra `attento` e `affaticato`. Allo stato finale si applica la stessa isteresi di 2 s, così il sistema completo a 3 classi è direttamente confrontabile con le sole regole e con la baseline di classe più frequente.
- **Requisiti prestazionali:** esecuzione in tempo reale su portatile **senza GPU** (almeno **15 fps** su CPU; verificato a ~30 fps con iPhone DroidCam e Media Foundation); avvio in meno di un minuto, inclusi i 10 s di calibrazione automatica iniziale.
- **Privacy by design:** il video **non viene mai salvato su disco**, nemmeno temporaneamente. Vengono salvate solo feature numeriche per frame in formato `.parquet`, esclusivamente in locale e solo per i membri del gruppo che hanno dato consenso esplicito (`--no-save` per eventuali volontari in demo).

---

## Struttura del repository

```text
focusguard/
├── README.md                  # questa guida
├── canvas.md                  # obiettivo, metrica, baseline, eval set, rischi e criteri di successo
├── eval_set.md                # protocollo di registrazione e 13 casi di test con etichetta attesa
├── registro.md                # registro delle decisioni tecniche e dell'uso dell'AI
├── config.yaml                # tutte le soglie e i parametri (mai cablati nel codice)
├── requirements.txt           # dipendenze Python
├── models/                    # face_landmarker.task + checkpoint modello (gitignored)
├── data/                      # feature numeriche e dati locali, mai video in git (gitignored)
├── planning/                  # piano della giornata, task e guida al red team
└── src/
    ├── config.py              # caricamento configurazione
    ├── capture.py             # apertura camera/stream, risoluzione, FPS
    ├── landmarks.py           # wrapper MediaPipe FaceLandmarker (solo Tasks API, mai solutions)
    ├── features.py            # EAR, MAR, posa della testa, iride, blendshapes
    ├── temporal.py            # calibrazione 10 s e finestre scorrevoli (PERCLOS, sbadigli, sguardo)
    ├── rules.py               # baseline a soglie + isteresi
    ├── live.py                # demo live OpenCV con overlay, grafico EAR e banner pausa
    ├── record.py              # registrazione eval set con etichettatura live da tastiera
    ├── extract_rldd.py        # estrazione feature dai video UTA-RLDD
    ├── dataset.py             # finestre da 3 s (passo 0,5 s), split per persona e normalizzazione z-score
    ├── model.py               # architettura 1D-CNN (attento vs affaticato) e predictor
    ├── train.py               # cross-validation per persona e addestramento 1D-CNN su RLDD
    ├── train_rf.py            # baseline intermedia RandomForest su statistiche per finestra (mean/std/min/max)
    └── evaluate.py            # valutazione sull'eval set: classe più frequente vs regole vs regole+RF vs regole+1D-CNN
```

---

## Setup

### Windows (Python 3.11 o 3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Mac / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- OpenCV arriva con mediapipe (`opencv-contrib-python`): non installare anche `opencv-python`, perché due `cv2` vanno in conflitto. Chi li ha entrambi (venv creati prima di questa modifica) deve lanciare:
  ```
  pip uninstall -y opencv-python
  pip install --force-reinstall opencv-contrib-python
  ```
- Il modello `models/face_landmarker.task` si scarica automaticamente al primo avvio.
- Tutte le soglie e i parametri di camera, segnali, regole, dataset e registrazione sono in [`config.yaml`](config.yaml).
- Di default `camera.source` punta allo stream DroidCam su hotspot iPhone (`http://172.20.10.1:4747/video`); su Windows `use_dshow: false` abilita Media Foundation (30 fps invece dei ~10 fps di DirectShow sulla webcam del portatile).

---

## Come si lancia

Eseguire i comandi dalla cartella `focusguard/`:

| Comando | Cosa fa |
|---|---|
| `python -m src.capture` | prova la camera (`s` cambia sorgente, `q` esce) |
| `python -m src.landmarks` | disegna occhi, iride e bocca |
| `python -m src.features` | stampa EAR, MAR, yaw, pitch, sguardo |
| `python -m src.temporal` | test su sequenza sintetica, senza camera |
| `python -m src.rules` | test delle regole e dell'isteresi su sequenza sintetica |
| `python -m src.live` | demo live (`c` ricalibra EAR/posa, `s` cambia sorgente, `q` esce e salva le feature) |
| `python -m src.record --participant p01 --session s1` | registra l'eval set: `1` attento, `2` distratto, `3` affaticato, `0` scarta, `c` ricalibra, `q` salva |
| `python -m src.extract_rldd` | estrae le feature dai video UTA-RLDD in `data/rldd_videos/<persona>/<0\|10>.*` (prova veloce: `--limit 1 --max-seconds 30`) |
| `python -m src.dataset` | crea finestre da 3 s e split per persona dai parquet (`--synthetic` per test senza file) |
| `python -m src.model` | verifica forme input/output e numero parametri della 1D-CNN |
| `python -m src.train` | cross-validation per persona e training 1D-CNN su RLDD (`--synthetic` per test veloce) |
| `python -m src.train_rf` | cross-validation per persona e training baseline RandomForest su statistiche per finestra (`--synthetic` per test veloce) |
| `python -m src.evaluate` | valuta sull'eval set (classe più frequente, regole, regole + RF, regole + 1D-CNN) e aggiorna `risultati.md` (`--synthetic` per test veloce) |

Opzioni utili per `src.live`:
- `python -m src.live --source 0` usa la webcam integrata del portatile (o `--source 1` per una seconda camera)
- `python -m src.live --source http://IP:4747/video` usa DroidCam via rete / hotspot
- `python -m src.live --no-save` non salva nulla su disco (obbligatorio per volontari esterni durante la demo)

---

## Ambito

| Cosa sa fare | Cosa non sa fare (dichiarato) |
|---|---|
| Monitorare **una persona alla volta**, seduta davanti allo schermo, camera frontale, luce da interni | Gestire più persone nell'inquadratura, occhiali da sole, volto molto coperto o forte controluce |
| Rilevare distrazione **visibile**: sguardo/testa fuori dallo schermo, uso del telefono, volto assente | Rilevare distrazione "mentale" con gli occhi puntati sullo schermo (*mind-wandering*) |
| Rilevare segnali visivi di fatica: chiusure lente e prolungate degli occhi (PERCLOS), sbadigli, testa che cala | Fare diagnosi medica, misure cliniche della sonnolenza o operare alla guida / in contesti di sicurezza (*safety-critical*) |
| Funzionare subito su un utente nuovo tramite 10 s di calibrazione automatica iniziale | Offrire personalizzazione profonda o adattamento continuo sul singolo utente |

---

## Limiti noti e considerazioni etiche

### Limiti tecnici e di contesto
- **Sguardo fuori schermo senza calibrazione dedicata:** oltre ai 10 s automatici di baseline iniziale (EAR e posa neutra) non esiste una calibrazione multipunto dello sguardo. L'accuratezza dipende dalla posizione della camera rispetto al monitor, dalla distanza del viso e da eventuali occhiali da vista.
- **Sensibilità alla luce e agli occhiali:** luce scarsa, controluce o riflessi sulle lenti degradano l'estrazione dei landmark, riducendo l'affidabilità di EAR e posizione dell'iride. I casi limite luce scarsa (`s2`) e occhiali da vista (`s3`) vengono valutati separatamente in [`eval_set.md`](eval_set.md).
- **Ritardo nel ritorno allo stato `attento` dopo fatica:** le regole usano finestre lunghe (PERCLOS su 60 s, sbadigli su 2 minuti). In uso reale, dopo episodi di fatica il sistema può rimanere su `affaticato` per 1–2 minuti anche quando l'utente torna vigile.
- **Stabilità della camera del telefono:** lo streaming via rete può introdurre latenza o disconnessioni (piano di ripiego: webcam integrata del PC con `--source 0`).

### Limiti dei dati (addestramento ed eval set)
- **Etichette UTA-RLDD rumorose e a livello di intero video:** per il training usiamo il fold 1 di UTA-RLDD (~12 persone, video `0` sveglio → `attento` e `10` assonnato → `affaticato`; classe `5` esclusa). Ogni video dura ~10 minuti con un'unica etichetta KSS autodichiarata: singole finestre da 3 s possono quindi contenere tratti non rappresentativi della classe del video, oltre a provenire da camere e angolazioni diverse dalle nostre. UTA-RLDD non dichiara una licenza esplicita: è usato solo a scopo didattico, estraendo unicamente feature numeriche e cancellando subito i video, con citazione di Ghoddoosian et al., *A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection*, CVPRW 2019 (`arXiv:1904.07312`).
- **Fatica recitata nell'eval set:** le registrazioni del nostro eval set usano fatica simulata, diversa dalla sonnolenza reale presente in UTA-RLDD.
- **Solo 4 volti e stessa stanza:** l'eval set include i soli 4 membri del gruppo nella stessa stanza; i numeri (F1 macro, accuracy, matrice di confusione) sono quindi indicativi e vengono riportati anche per singola persona.
- **Soglie tarate dalle stesse persone:** le stesse 4 persone che compaiono nell'eval set hanno anche tarato le soglie dal vivo (pur senza mai usare i file dell'eval set); i risultati possono risultare ottimisti rispetto a un utente estraneo.
- **Casi non coperti dall'eval set:** l'ordine dei casi in `s1` evita di proposito l'effetto coda dei segnali di fatica nel passaggio a `attento` (quindi l'eval set non misura quel ritardo); inoltre guardare la tastiera mentre si scrive e coprirsi la bocca con la mano mentre si sbadiglia non rientrano nei casi registrati.

### Etica e uso improprio
Uno strumento che stima attenzione e fatica potrebbe essere usato impropriamente da datori di lavoro o scuole per **sorvegliare** le persone. **Non è un uso previsto né supportato:** FocusGuard è progettato esclusivamente come supporto personale per chi studia o lavora al PC, gira interamente in locale, non trasmette dati a server esterni e non salva mai immagini o video. I dati numerici di sessione restano sotto il pieno controllo dell'utente.

---

## Uso dell'AI

In linea con la policy dell'hackathon, gli assistenti AI sono stati usati come **copilota** sotto verifica del team:
- **Contesto, pianificazione e documentazione:** supporto alla stesura di `FocusGuard_contesto.md`, piano della giornata (`planning/`), bozze di [`canvas.md`](canvas.md), [`eval_set.md`](eval_set.md), [`registro.md`](registro.md) e di questo `README.md`.
- **Codice e automazione:** generazione dello scheletro iniziale dei moduli in `src/` (incluso `src/dataset.py`) e di `config.yaml`, configurazione sorgente camera/DroidCam e script di download selettivo via HTTP Range per UTA-RLDD (solo video `0.*` e `10.*`).
- **Verifica API:** controllo dell'interfaccia effettiva di MediaPipe (`FaceLandmarker` Tasks API al posto del modulo legacy `mediapipe.solutions`, rimosso nelle versioni recenti).

**Verifiche manuali svolte dal team:**
- controllo del pacchetto `mediapipe` e del codice per escludere qualsiasi uso di `mediapipe.solutions`;
- audit del codice (`VideoWriter`, `imwrite` e scritture su file) per garantire che nessun frame video venga mai scritto su disco;
- verifica su camera reale (`python -m src.live` a ~30 fps), test sintetico di `src/dataset.py` e controllo che tutte le soglie restino in `config.yaml`.

Il log completo delle decisioni, dei controlli e di eventuali errori dell'AI è mantenuto in [`registro.md`](registro.md).
