# FocusGuard

Monitor di attenzione e fatica in tempo reale via webcam, sviluppato dal gruppo **DenBOA** (Hackathon ITS Verona, corso AI Developer & Data Analyst).

Una camera frontale (telefono collegato come webcam, oppure webcam integrata del PC) estrae i landmark del viso con **MediaPipe Tasks API (`FaceLandmarker`)** e calcola segnali per frame (EAR, MAR, posa della testa, posizione dell'iride, blendshapes) e temporali (PERCLOS, ammiccamenti/min, sbadigli, % sguardo fuori schermo). Su questi segnali confrontiamo una **baseline a soglie con isteresi** con una **1D-CNN** addestrata su serie temporali (finestre da 3 s) per stimare lo stato dell'utente: **attento**, **distratto** o **affaticato**, mostrando un avviso di pausa quando serve.

**Privacy by design:** il video non viene mai salvato su disco, nemmeno temporaneamente. Su disco finiscono solo feature numeriche per frame (`.parquet`), in locale, per i soli membri del gruppo con consenso esplicito (`--no-save` per i volontari esterni).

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

Il modello `models/face_landmarker.task` viene scaricato automaticamente al primo avvio.
Tutte le soglie e i parametri di configurazione vivono in [`config.yaml`](config.yaml) (mai cablati nel codice).

---

## Come si lancia

Eseguire i comandi dalla cartella `focusguard/`:

| Comando | Cosa fa |
|---|---|
| `python -m src.capture` | prova la camera (`s` cambia sorgente, `q` esce) |
| `python -m src.landmarks` | disegna contorni occhi, iride e bocca |
| `python -m src.features` | stampa EAR, MAR, yaw, pitch e posizione sguardo |
| `python -m src.temporal` | test dei segnali temporali su sequenza sintetica, senza camera |
| `python -m src.rules` | test delle regole e dell'isteresi su sequenza sintetica |
| `python -m src.live` | demo live (`c` ricalibra EAR/posa, `s` cambia sorgente, `q` esce e salva le feature) |
| `python -m src.record --participant p01 --session s1` | registra l'eval set con etichettatura live: `1` attento, `2` distratto, `3` affaticato, `0` scarta, `c` ricalibra, `q` salva |
| `python -m src.extract_rldd` | estrae le feature dai video UTA-RLDD in `data/rldd_videos/<persona>/<0\|10>.*` (prova veloce: `--limit 1 --max-seconds 30`) |

Opzioni utili per la demo live:
- `python -m src.live --source 1` seleziona la camera con indice `1`
- `python -m src.live --source http://IP:4747/video` usa DroidCam via rete locale
- `python -m src.live --no-save` disattiva il salvataggio delle feature in uscita (da usare con volontari esterni)

Documenti di progetto collegati:
- [`canvas.md`](canvas.md) — obiettivo, metrica, baseline, eval set e rischi (fissati prima dei risultati)
- [`eval_set.md`](eval_set.md) — protocollo di registrazione e casi di test con etichetta attesa
- [`registro.md`](registro.md) — registro delle decisioni tecniche e dell'uso dell'AI

---

## Ambito

| Cosa sa fare | Cosa non sa fare (dichiarato) |
|---|---|
| Monitorare **una persona alla volta**, seduta davanti allo schermo con camera frontale e luce da interni | Gestire più persone nell'inquadratura, occhiali da sole, volto molto coperto o forte controluce |
| Rilevare distrazione **visibile**: sguardo/testa fuori dallo schermo, uso del telefono, volto assente | Rilevare distrazione "mentale" con gli occhi puntati sullo schermo (*mind-wandering*) |
| Rilevare segnali visivi di fatica: chiusure lente/prolungate degli occhi (PERCLOS), sbadigli, testa che cala | Fare diagnosi medica, misure cliniche di sonnolenza o operare alla guida / in contesti di sicurezza (*safety-critical*) |
| Funzionare subito su un utente nuovo tramite calibrazione automatica iniziale di 10 s (EAR e posa base) | Offrire personalizzazione profonda o adattamento continuo sul singolo utente |

---

## Limiti noti

1. **Fatica recitata nell'eval set:** le registrazioni del nostro eval set usano fatica simulata (occhi socchiusi, ammiccamenti lenti, sbadigli volontari, testa che cala), che differisce dalla sonnolenza reale su cui è addestrata la 1D-CNN (UTA-RLDD).
2. **Solo 4 volti nell'eval set:** l'eval set raccoglie i 4 membri del gruppo (~6–8 min ciascuno). I numeri (F1 macro, accuracy, matrice di confusione) sono quindi indicativi e riportati anche per singola persona, non statisticamente conclusivi sulla popolazione generale.
3. **Etichette UTA-RLDD rumorose e a livello di video:** il dataset di addestramento (fold 1, classi `0` sveglio e `10` assonnato; classe `5` esclusa) assegna un'unica etichetta KSS autodichiarata a interi video da ~10 minuti. Singole finestre da 3 s possono quindi contenere momenti non rappresentativi della classe del video, oltre a provenire da camere e angolazioni diverse dal nostro setup. Inoltre UTA-RLDD non dichiara una licenza esplicita: viene usato esclusivamente a scopo didattico, estraendo solo feature numeriche e cancellando subito i video, citando gli autori (Ghoddoosian et al., *A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection*, CVPRW 2019, arXiv:1904.07312).
4. **Sguardo fuori schermo senza calibrazione dedicata:** oltre ai 10 s automatici di baseline iniziale non è prevista una calibrazione multipunto dello sguardo. La stima dipende quindi dalla posizione della camera rispetto al monitor, dalla distanza dell'utente e da eventuali occhiali da vista.
5. **Sensibilità alla luce:** scarsa illuminazione, controluce o riflessi sulle lenti degli occhiali degradano il rilevamento dei landmark, riducendo l'affidabilità di EAR e posizione dell'iride.
6. **Stabilità della sorgente video:** lo streaming dal telefono può introdurre latenza o disconnessioni (piano di ripiego: webcam integrata del PC).

*(Sezione da integrare in fase 5 con i limiti e i casi di errore istruttivi emersi dal red team.)*

---

## Uso dell'AI

Seguendo la policy dell'hackathon, l'assistente AI è stato usato come **copilota** lungo tutto il progetto:
- stesura del contesto tecnico, del piano operativo e dei prompt per task (`FocusGuard_contesto.md`, `planning/`);
- generazione dello scheletro iniziale dei moduli in `src/`, di `config.yaml`, della bozza di `registro.md`, di questo `README.md` e dello script di estrazione selettiva dei video UTA-RLDD;
- verifica delle API effettive di MediaPipe (`FaceLandmarker` Tasks API al posto di `mediapipe.solutions`, rimosso dalle versioni recenti).

**Verifiche svolte manualmente dal team:**
- controllo diretto del pacchetto `mediapipe` e del codice per confermare l'assenza di `mediapipe.solutions`;
- audit del codice (`VideoWriter`, `imwrite`, scritture su disco) per verificare che nessun frame video venga mai salvato;
- verifica che tutte le soglie stiano in `config.yaml` e taratura empirica sul vivo con camera reale.

Il dettaglio completo delle decisioni, dei controlli e degli eventuali errori proposti dall'AI è tracciato in [`registro.md`](registro.md).
