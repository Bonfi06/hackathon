# FocusGuard

Monitor di attenzione e fatica in tempo reale via webcam, sviluppato dal gruppo **DenBOA** (Lorenzo Massenz, Edoardo Massafra, Andrea Pighi, Pietro Bonfada) — Hackathon ITS Verona, corso AI Developer & Data Analyst.

## Cosa fa

Chi lavora o studia a lungo al PC spesso non si accorge di quando perde l'attenzione o è troppo stanco. FocusGuard analizza il flusso video di una camera frontale (iPhone collegato come webcam via DroidCam, oppure webcam integrata del portatile) e stima in tempo reale lo stato dell'utente tra **`attento`**, **`distratto`** e **`affaticato`**, mostrando i segnali a schermo e un banner **"FAI UNA PAUSA"** quando la fatica persiste.

### Pipeline tecnica

```text
Camera (telefono / webcam)
  └─► MediaPipe FaceLandmarker (Tasks API, modalità VIDEO, 478 landmark + iride + blendshapes + posa)
        └─► Feature per frame (EAR, MAR, yaw/pitch/roll, iride, blendshapes, face_present)
              ├─► Segnali temporali (PERCLOS 60 s, ammiccamenti/min, sbadigli 60 s, % fuori schermo 10 s, calo testa)
              │     └─► Baseline a soglie (rules.py) ──────────────┐
              └─► Finestre scorrevoli da 3 s (passo 0,5 s)         ├──► Isteresi 1,5 s ──► Stato live + avviso pausa
                    └─► 1D-CNN PyTorch (attento vs affaticato) ────┘
                                                                   └──► Feature numeriche (.parquet)
```

- **Combinazione regole + modello:** se le regole rilevano **`distratto`** (sguardo fuori schermo o volto assente, segnale geometrico diretto), vince `distratto`; altrimenti il risultato è `affaticato` solo se regole **e** 1D-CNN sono d'accordo (combinazione `and`, scelta sul dev set in T32; la 1D-CNN è addestrata su finestre da 3 s di UTA-RLDD più il dev set, 14 canali simmetrici e relativi alla calibrazione). Allo stato finale si applica la stessa isteresi di **1,5 s**, così il sistema completo a 3 classi è direttamente confrontabile con le sole regole e con la baseline di classe più frequente. Sull'eval set le sole regole arrivano a F1 macro **0,901** (era 0,824 al checkpoint 3; classe più frequente 0,180) e nessun modello le batte (regole + RandomForest 0,901, regole + 1D-CNN 0,868; vedi [`risultati.md`](risultati.md)): la demo live parte sulle **regole** (tasto `b`) e mostra **regole + 1D-CNN** (tasto `m`) come confronto.
- **Requisiti prestazionali:** esecuzione in tempo reale su portatile **senza GPU** (almeno **15 fps** su CPU; verificato a ~30 fps con iPhone DroidCam e Media Foundation); avvio in meno di un minuto, inclusi i 10 s di calibrazione automatica iniziale.
- **Privacy by design:** il video **non viene mai salvato su disco**, nemmeno temporaneamente. Vengono salvate solo feature numeriche per frame in formato `.parquet`, esclusivamente in locale e solo per i membri del gruppo che hanno dato consenso esplicito (`--no-save` per eventuali volontari in demo).

---

## Struttura del repository

```text
focusguard/
├── README.md                  # questa guida
├── canvas.md                  # obiettivo, metrica, baseline, eval set, rischi e criteri di successo
├── eval_set.md                # protocollo di registrazione (eval set + dev set) e 13 casi con etichetta attesa
├── risultati.md               # numeri sull'eval set, incertezza bootstrap, caso di errore e limiti emersi
├── registro.md                # registro delle decisioni tecniche, cambi dopo il freeze e uso dell'AI
├── config.yaml                # tutte le soglie e i parametri (mai cablati nel codice)
├── requirements.txt           # dipendenze Python
├── models/                    # face_landmarker.task + checkpoint modello (gitignored)
├── data/                      # feature numeriche e dati locali, mai video in git (gitignored)
├── planning/                  # piano della giornata, task e guida al red team
└── src/
    ├── config.py              # caricamento configurazione
    ├── capture.py             # apertura camera/stream, risoluzione, FPS
    ├── landmarks.py           # wrapper MediaPipe FaceLandmarker (solo Tasks API, mai solutions)
    ├── features.py            # EAR, MAR, posa della testa, iride, blendshapes (21 colonne congelate)
    ├── temporal.py            # calibrazione 10 s e finestre scorrevoli (PERCLOS, sbadigli, sguardo, testa)
    ├── rules.py               # baseline a soglie + isteresi (1,5 s)
    ├── live_model.py          # inferenza 1D-CNN live sul buffer degli ultimi 3 s (regole + modello)
    ├── live.py                # demo live OpenCV con overlay, grafico EAR, tasti b/m e banner pausa
    ├── tune_signals.py        # strumento di taratura interattiva dei segnali (solo numeri in data/tuning/)
    ├── record.py              # registrazione manuale con etichettatura da tastiera
    ├── record_guided.py       # registrazione guidata con scaletta automatica e beep (--dev per dev set)
    ├── extract_rldd.py        # estrazione feature dai video UTA-RLDD
    ├── dataset.py             # finestre da 3 s (passo 0,5 s), ricalcolo temporale, 14 canali L/R simmetrici, z-score
    ├── model.py               # architettura 1D-CNN (attento vs affaticato) e predictor
    ├── train.py               # cross-validation per persona e addestramento 1D-CNN su RLDD
    ├── train_rf.py            # baseline intermedia RandomForest su statistiche per finestra (mean/std/min/max)
    └── evaluate.py            # valutazione su eval/dev set (--dev, --synthetic), bootstrap a blocchi e risultati.md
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
| `python -m src.live` | demo live (`b` solo regole [default], `m` regole + 1D-CNN, `c` ricalibra, `s` sorgente, `q` esce) |
| `python -m src.live_model` | self-test del wrapper 1D-CNN live su sequenza sintetica |
| `python -m src.record_guided --participant p01 --session s1` | registrazione guidata del protocollo `eval_set.md` (`--dev` salva in `data/dev/`) |
| `python -m src.record --participant p01 --session s1` | registrazione manuale da tastiera (`1` attento, `2` distratto, `3` affaticato, `0` scarta, `q` salva) |
| `python -m src.extract_rldd` | estrae le feature dai video UTA-RLDD in `data/rldd_videos/<persona>/<0\|10>.*` (prova veloce: `--limit 1 --max-seconds 30`) |
| `python -m src.dataset` | crea finestre da 3 s e split per persona dai parquet (`--synthetic` per test senza file) |
| `python -m src.model` | verifica forme input/output e numero parametri della 1D-CNN |
| `python -m src.train` | cross-validation per persona e training 1D-CNN su RLDD (`--synthetic` per test veloce) |
| `python -m src.train_rf` | cross-validation per persona e training baseline RandomForest su statistiche per finestra (`--synthetic` per test veloce) |
| `python -m src.evaluate` | valuta sull'eval set (4 sistemi + IC 95% bootstrap) e aggiorna `risultati.md` (`--dev` per dev set, `--synthetic` per test) |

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

## Limiti noti, errori istruttivi e considerazioni etiche

### Errori più istruttivi emersi nelle prove (dettagli in [`risultati.md`](risultati.md))
- **C06 — Telefono guardato solo con gli occhi (45% corretto al checkpoint 3 → `affaticato`; 79% dopo T29):** a testa ferma, guardare in basso abbassa le palpebre e porta l'EAR sotto soglia nel 36% dei frame (quanto nella fatica recitata C07, 35%), mentre `eyeLookDown` medio (0,58) supera di poco la soglia (0,55). È un limite intrinseco della geometria EAR: "occhi in basso" e "occhi socchiusi per stanchezza" sono quasi indistinguibili a testa ferma. T29 separa i due casi con l'EAR (occhio socchiuso che guarda in basso = fuori schermo), ma sull'eval set costa qualcosa sulla fatica recitata (C07 90% → 83%).
- **C09 — Sbadigli e testa che cala (61,2% corretto al checkpoint 3 → `distratto`; 84% a fine settimana):** durante uno sbadiglio la testa arretra fino a superare `offscreen_pitch_deg` (20°), e nelle regole la distrazione ha priorità sulla fatica. La correzione T35 copre l'addormentamento con testa chinata oltre 22° per ≥2 s a occhi chiusi, ma se la testa cade abbastanza da far perdere il volto al detector scatta comunque `distratto` ("volto assente"). La correzione che ha funzionato è T37: durante e subito dopo uno sbadiglio conta come fuori schermo solo la testa girata (C09 61% → 93% da sola).
- **Cambio di dominio dei modelli addestrati su RLDD:** in validazione per persona su UTA-RLDD la 1D-CNN raggiunge F1 macro **0,763** (16 canali) / **0,717** (14 canali simmetrici) e il RandomForest **0,579** / **0,585**, ma sull'eval set (e sul dev set separato in `aula_2`) entrambi peggioravano le regole (al checkpoint 3: **0,824** regole vs **0,773** RF e **0,755** 1D-CNN) a causa di falsi allarmi di fatica su `attento` (lettura e scorrimento pagina). Né l'addestramento anche sul nostro dev set (T31, un modello per persona esclusa) né la combinazione `and` (T32) li fanno superare le regole: a fine settimana RF 0,901 (pari alle regole, perché non le contraddice quasi mai) e 1D-CNN 0,868 (differenza −0,032, intervallo tutto sotto lo 0). Rimuovere l'asimmetria sinistra/destra (T27) elimina la scorciatoia sul singolo occhio, ma conferma che il divario è soprattutto **cambio di dominio** tra sonnolenza reale a casa (RLDD) e fatica recitata in aula con iPhone.

### Limiti tecnici e di contesto
- **Sguardo fuori schermo senza calibrazione dedicata:** oltre ai 10 s automatici di baseline iniziale (EAR e posa neutra) non esiste una calibrazione multipunto dello sguardo. `offscreen_gaze_h` (0,18) è al limite (angoli dello schermo 0,17 vs occhi di lato 0,20), quindi lo sguardo laterale a testa ferma è poco affidabile.
- **Transizione rapida verso il telefono:** quando si abbassa lo sguardo verso il tavolo, l'EAR scende ~0,6–0,8 s prima che la testa si inclini, potendo attivare temporaneamente `long_closure_s` (0,5 s) e un falso `affaticato`. T36 (alzare `long_closure_s`) peggiorava il dev set ed è stata chiusa; il caso è coperto in parte da T29.
- **Luce scarsa non misurata (`s2`):** in aula non si riesce a spegnere la luce e la demo si fa con la luce accesa, quindi il gruppo ha deciso di non registrare `s2` (T33). Con poca luce o in controluce landmark, EAR e iride non sono verificati.
- **Occhiali (`s3`) misurati su una sola persona:** `p04_s3` (T33), con occhiali da vista che p04 di solito non porta: con le regole C12 (attento) e C13 (affaticato) sono al 100% delle finestre, come senza occhiali in `p04_s1`. La calibrazione assorbe la differenza (EAR a occhi aperti 0,366 con occhiali contro 0,334 senza; soglia occhi chiusi 0,257 contro 0,234). È un solo file da 79 s in luce normale: riflessi forti sulle lenti e montature spesse non sono provati. p01 e p03 portano sempre gli occhiali e li hanno anche in `s1`.
- **Ritorno allo stato `attento` dopo la fatica:** PERCLOS e sbadigli guardano indietro 60 s, quindi fino a T39 lo stato restava `affaticato` 40–50 s anche con l'utente di nuovo vigile. Da T39 (`rules.fatigued_recovery_s` = 10 s) si torna `attento` se per 10 s non ci sono chiusure prolungate (oltre 0,5 s), sbadigli o testa che cala: sul dev set il verde arriva in circa 10 s. Il rovescio: una fatica fatta solo di ammiccamenti brevi e fitti, senza chiusure prolungate, non tiene acceso il rosso. L'eval set non misura questo ritorno, perché nel protocollo dopo la fatica viene sempre `distratto`.
- **Stabilità della camera del telefono:** lo streaming via rete richiede l'hotspot del telefono (il Wi-Fi scolastico isola i dispositivi); piano di ripiego verificato: webcam integrata del PC con `--source 0` (~30 fps).

### Limiti dei dati (addestramento ed eval set)
- **UTA-RLDD (23/24 video del Fold 1):** `06/0.mp4` mancante per limite di quota Google Drive in T02 (11 persone complete + `06/10.mp4`, 25.692 finestre). Ogni video dura ~10 minuti con un'unica etichetta KSS autodichiarata: singole finestre da 3 s possono essere rumorose (es. `rldd_02` e `rldd_12` con PERCLOS basso o invertito). UTA-RLDD non dichiara una licenza esplicita: è usato solo a scopo didattico, estraendo unicamente feature numeriche e cancellando subito i 14 GB di video, con citazione di Ghoddoosian et al., *A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection*, CVPRW 2019 (`arXiv:1904.07312`).
- **Fatica recitata e solo 4 volti:** l'eval set (2775 finestre) e il dev set (2784 finestre) includono i soli 4 membri del gruppo con fatica simulata. Con 4 persone gli intervalli di confidenza bootstrap al 95% sono larghi (regole a fine settimana **0,833–0,960**, per persona da 0,825 a 0,975): i numeri sono indicativi e potrebbero risultare ottimisti rispetto a estranei, anche perché le stesse persone hanno tarato le regole (sul dev set e dal vivo, mai sull'eval set).
- **Casi non coperti e red team:** l'ordine dei casi in `s1` evita di proposito l'effetto coda dei segnali di fatica nel passaggio a `attento`; guardare la tastiera mentre si scrive e coprirsi la bocca sbadigliando non sono nei casi. Lo scambio di red team inter-gruppo non si è tenuto nella prima giornata: i limiti documentati derivano da eval set congelato, dev set separato e stress-test dal vivo.

### Etica e uso improprio
Uno strumento che stima attenzione e fatica potrebbe essere usato impropriamente da datori di lavoro o scuole per **sorvegliare** le persone. **Non è un uso previsto né supportato:** FocusGuard è progettato esclusivamente come supporto personale per chi studia o lavora al PC, gira interamente in locale, non trasmette dati a server esterni e non salva mai immagini o video. I dati numerici di sessione restano sotto il pieno controllo dell'utente.

---

## Uso dell'AI

In linea con la policy dell'hackathon, gli assistenti AI (**Claude Code** e **Antigravity**) sono stati usati come **copilota** sotto controllo del team:
- **Contesto, pianificazione e documentazione:** supporto alla stesura di `FocusGuard_contesto.md`, piano della giornata (`planning/`), [`canvas.md`](canvas.md), [`eval_set.md`](eval_set.md), [`registro.md`](registro.md) e di questo `README.md`.
- **Codice e sperimentazione:** moduli in `src/` (`dataset.py`, `model.py`, `train.py`, `train_rf.py`, `evaluate.py`, `live_model.py`, `record_guided.py`, `tune_signals.py`), ricalcolo temporale al caricamento, simmetria L/R (T27), bootstrap a blocchi (T25) e script di download selettivo UTA-RLDD.
- **Analisi e diagnostica:** rigiocata offline delle registrazioni di taratura (T05, T06, T35) e diagnosi dei falsi allarmi della 1D-CNN per canale.

**Verifiche manuali svolte dal team:**
- controllo del pacchetto `mediapipe` (1.3.0) e del codice per escludere qualsiasi uso di `mediapipe.solutions`;
- audit del codice (`VideoWriter`, `imwrite` e scritture su file) per garantire che nessun frame video venga mai scritto su disco, più rimozione dei 14 GB di video UTA-RLDD dopo l'estrazione;
- prove reali davanti alla camera (`src.live` a ~29–30 fps sia su iPhone DroidCam sia su webcam Mac), registrazioni di eval set e dev set e verifica che tutte le soglie restino in `config.yaml`;
- individuazione e correzione di errori proposti dall'AI (es. uso di `eyeBlink ≥ 0,4` poi smentito dal vivo su telefono, e confusione iniziale su C09 tra testa a occhi chiusi e a occhi aperti).

Il log completo delle decisioni, dei controlli e degli errori dell'AI è mantenuto in [`registro.md`](registro.md).
