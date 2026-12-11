# FocusGuard

Monitor di attenzione e fatica via webcam (MediaPipe FaceLandmarker + deep learning). Progetto del gruppo DenBOA, Hackathon Verona.
Il video non viene mai salvato su disco: si salvano solo feature numeriche per frame.

## Setup (Windows, Python 3.11 o 3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Su Mac/Linux: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.
Il modello `models/face_landmarker.task` si scarica da solo al primo avvio.

## Avvio

| Comando | Cosa fa |
|---|---|
| `python -m src.capture` | prova la camera (`s` cambia sorgente, `q` esce) |
| `python -m src.landmarks` | disegna occhi, iride e bocca |
| `python -m src.features` | stampa EAR, MAR, yaw, pitch, sguardo |
| `python -m src.temporal` | test su sequenza sintetica, senza camera |
| `python -m src.rules` | test delle regole su sequenza sintetica |
| `python -m src.live` | demo live (`c` ricalibra, `s` sorgente, `q` esce e salva le feature) |
| `python -m src.record --participant p01 --session s1` | registra il dataset: `1` attento, `2` distratto, `3` affaticato, `0` scarta, `q` salva |
| `python -m src.extract_rldd` | estrae le feature dai video UTA-RLDD in `data/rldd_videos/<persona>/<0|10>.*` (prova veloce: `--limit 1 --max-seconds 30`) |

`python -m src.live --source 1` sceglie la camera 1; `--source http://IP:4747/video` usa DroidCam via rete;
`--no-save` non salva nulla (per i volontari esterni).

Tutte le soglie sono in `config.yaml`.

## Ambito e limiti

Da completare (sezione del canvas).

## Uso dell'AI

Da completare: vedi `registro.md`.
