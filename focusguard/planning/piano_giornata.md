# FocusGuard · Piano della giornata (gruppo DenBOA)

Tutti lavorano in parallelo, ognuno sul proprio portatile. Il PC principale è il Windows 32 GB di Lorenzo: lì girano RLDD, il training e la demo.
Ore relative all'inizio (H0); orari indicativi con partenza alle 10:45, pausa pranzo esclusa.
Ogni task ha un prompt pronto da incollare nell'assistente AI: lo trovi nella issue su GitHub o in `tasks.json`.

## Regole per tutti

- In `config.yaml` ognuno tocca solo la propria sezione: P1 `camera` e `live`, P2 `calibration`, `temporal`, `dataset`, `model`; P3 `rules`.
- Ogni decisione che cambia il sistema va in `registro.md`, compreso come abbiamo usato l'AI.
- Mai salvare video; registrare solo i membri del gruppo, con consenso.
- Metrica, baseline ed eval set non si cambiano dopo il checkpoint 3.
- Regola d'oro: si va avanti sempre da qualcosa che funziona. Se il modello non è pronto entro H5, la demo usa le regole.

## Timeline

| Fase | Ore | Orario indicativo | Traguardo |
| --- | --- | --- | --- |
| Fase 0 · Setup e canvas | H0–H0.5 | 10:45–11:15 | checkpoint 1: canvas |
| Fase 1 · Demo verticale | H0–H2 | 10:45–12:45 | checkpoint 2: demo verticale che gira |
| Fase 2 · Dati e codice del modello | H2–H3.5 | 12:45–14:15 | — |
| Fase 3 · Numeri | H3.5–H5 | 14:15–15:45 | checkpoint 3: il nostro numero e quello della baseline |
| Fase 4 · Red team | H5–H5.5 | 15:45–16:15 | report degli attacchi |
| Fase 5 · Correzioni e fotografia | H5.5–H7.5 | 16:15–18:15 | la fotografia in hackathon_DenBOA/ |

Slot di registrazione dell'eval set (fase 2, sul portatile di P3): P1 12:45, P2 13:00, P4 13:15, P3 13:30 (con P4 ai tasti).

## Chi fa cosa

### P1 · Lorenzo · PC principale (Windows 32 GB): integrazione, camera, RLDD, training, demo

| Task | Quando | Fatto quando |
| --- | --- | --- |
| **T01** Setup ambiente e camera del telefono sul PC principale | H0-H0.5 | `python -m src.capture` mostra la camera del telefono e `python -m src.live` gira a 15 fps o più. |
| **T02** Avviare il download di UTA-RLDD (fold 1, video 0 e 10) | H0-H0.5 (poi in background) | Download partito; i video finiscono in `data/rldd_videos/<persona>/0.*` e `10.*`. |
| **T08** Sincronizzare e mostrare la demo verticale (checkpoint 2) | H1.5-H2 | Sul PC principale `live.py` gira con tutte le soglie unite; i 3 stati recitati funzionano; `feature_columns()` congelato. |
| **T09** Estrarre le feature da RLDD e cancellare i video | H2-H3.5 (in background) | Un parquet per video in `data/rldd/`; video cancellati; riga nel registro. |
| **T14** Addestrare la 1D-CNN su RLDD | H3.5-H4.5 | `models/fatigue_cnn.pt` salvato; F1 di validazione per persona annotato nel registro. |
| **T16** Integrare il modello nella demo live (tasto b/m) _(opzionale)_ | H4.5-H5 | In `live.py` il tasto `m` usa regole + modello, `b` solo regole, con la stessa isteresi. |
| **T21** Correggere i fallimenti gravi | H5.5-H6.5 | Fallimenti gravi corretti e ritestati; una riga nel registro per ognuno. |

### P2 · Segnali, poi codice del modello

| Task | Quando | Fatto quando |
| --- | --- | --- |
| **T05** Tarare i segnali: ammiccamenti, pitch, sguardo fuori schermo | H0-H1.5 | Gli ammiccamenti vengono contati correttamente, `pitch_down_sign` è verificato e guardare il telefono risulta 'fuori'. |
| **T10** Scrivere src/dataset.py (finestre e split per persona) | H1.5-H2.5 | `python -m src.dataset` crea le finestre da parquet RLDD e da registrazioni nostre e stampa forme e conteggi per classe. |
| **T11** Scrivere src/model.py e src/train.py (1D-CNN attento vs affaticato) | H2.5-H3.5 | `python -m src.train` addestra in meno di 10 minuti su CPU e salva `models/fatigue_cnn.pt` con le statistiche di normalizzazione. |
| **T17** Aggiungere la baseline RandomForest _(opzionale)_ | H4-H5 | Riga RandomForest nella tabella di evaluate.py. |
| **T22** Rivedere README e risultati con i limiti emersi | H5.5-H6.5 | README e risultati.md citano i limiti trovati dal red team e almeno un caso di errore istruttivo. |

### P3 · Regole, poi eval set e valutazione

| Task | Quando | Fatto quando |
| --- | --- | --- |
| **T06** Tarare le regole e l'isteresi recitando i 3 stati | H0-H1.5 | Recitando attento → distratto → affaticato lo stato cambia in modo credibile, senza sfarfallio. |
| **T07** Definire il protocollo e i 10+ casi dell'eval set | H0.5-H1.5 | `eval_set.md` con protocollo di registrazione e almeno 10 casi con etichetta attesa. |
| **T12** Registrare i 4 membri del gruppo (eval set) | H2-H3.5 | 4 file in `data/recordings/` (p01..p04), ~6-8 min ciascuno, con tutte e 3 le classi. |
| **T15** Scrivere src/evaluate.py e misurare sull'eval set (checkpoint 3) | H3.5-H5 | Tabella F1 macro, accuracy e matrice di confusione per: classe più frequente, regole, regole + 1D-CNN; risultati per persona; `risultati.md`. |
| **T20** Ricevere il red team e annotare i fallimenti | H5-H5.5 | Lista dei fallimenti ricevuti con gravità e decisione (correggere / dichiarare come limite). |

### P4 · Documenti e red team (Mac)

| Task | Quando | Fatto quando |
| --- | --- | --- |
| **T03** Scrivere canvas.md | H0-H0.5 | `canvas.md` compilato in tutte le voci, con metrica, baseline ed eval set scritti prima di qualunque risultato. |
| **T04** Creare registro.md con le prime decisioni e l'uso dell'AI | H0.5-H1 | `registro.md` con tabella Quando | Decisione | Alternative scartate | Perché | Cosa abbiamo misurato, e le righe di oggi. |
| **T13** Scrivere README.md e preparare il red team | H1-H3.5 | README con uso, ambito, limiti, uso dell'AI; lista di attacchi pronta per il gruppo da attaccare. |
| **T18** Aggiornare il registro con i numeri e congelare l'eval set | H4.5-H5 | Registro con i numeri di baseline e sistema; canvas aggiornato; eval set dichiarato congelato. |
| **T19** Attaccare il gruppo successivo (red team) | H5-H5.5 | `redteam_<gruppo>.md` lasciato nella loro cartella, una riga per fallimento riproducibile. |
| **T23** Fotografia: copiare la cartella in hackathon_DenBOA/ | H6.5-H7.5 | Cartella `hackathon_DenBOA/` nella cartella condivisa con codice, README, canvas, registro, eval_set, risultati e red team. |

## Dipendenze

| Task | Dipende da |
| --- | --- |
| T01 | — |
| T02 | — |
| T03 | — |
| T04 | T03 |
| T05 | — |
| T06 | — |
| T07 | — |
| T08 | T01, T05, T06 |
| T09 | T02, T08 |
| T10 | T05 |
| T11 | T10 |
| T12 | T07, T08 |
| T13 | T04 |
| T14 | T09, T11 |
| T15 | T10, T12 |
| T16 | T14 |
| T17 | T10 |
| T18 | T15 |
| T19 | T13 |
| T20 | T08 |
| T21 | T20 |
| T22 | T20 |
| T23 | T18, T19, T21 |

## Importare le task su GitHub Projects

GitHub Projects non importa file CSV, quindi lo script crea una issue per task (con il prompt dentro) e la aggiunge al Project.

```powershell
gh auth login
gh auth refresh -s project
python planning/import_github.py --repo OWNER/REPO --project-owner OWNER --project-number 1 --dry-run
python planning/import_github.py --repo OWNER/REPO --project-owner OWNER --project-number 1 --assign P1=login1 P2=login2 P3=login3 P4=login4
```

Il numero del Project è quello nell'URL (`.../projects/<numero>`). Con `--dry-run` vedi i comandi senza creare nulla.
