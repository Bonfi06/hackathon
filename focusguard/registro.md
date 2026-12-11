# FocusGuard · Registro delle decisioni (gruppo DenBOA)

Una riga per ogni decisione che cambia il sistema, compreso come abbiamo usato l'AI.
Metrica, baseline ed eval set sono in `canvas.md` e non si cambiano dopo il checkpoint 3.
"Quando" usa le ore del piano: H0 = inizio della giornata (10:45 circa), G1 = oggi 11/12.

## Decisioni

| Quando | Decisione | Alternative scartate | Perché | Cosa abbiamo misurato |
| --- | --- | --- | --- | --- |
| G1, prima di H0 | Landmark del viso con **MediaPipe Tasks API** (`FaceLandmarker`, modalità VIDEO, `detect_for_video`), mai `mediapipe.solutions` | `mediapipe.solutions.face_mesh`; dlib a 68 punti; `LIVE_STREAM` con callback | `solutions` non esiste più da mediapipe 0.10.31. La Tasks API dà 478 landmark con l'iride, le blendshapes e la matrice della posa (niente `solvePnP`). dlib non ha iride né blendshapes. La modalità VIDEO è sincrona, più semplice da debuggare | Su PyPI l'ultima versione (1.3.0) ha `FaceLandmarker.detect_for_video` con `output_face_blendshapes` e `output_facial_transformation_matrixes` e non contiene `solutions`. Nel codice nessun uso di `solutions` |
| G1, prima di H0 | **Dati ibridi**: addestramento su un sottoinsieme di **UTA-RLDD** (video 0 = sveglio → attento, 10 = assonnato → affaticato; il 5 scartato); i nostri dati solo per l'eval set | DAiSEE; NTHU-DDD; solo dati registrati da noi | RLDD: 60 persone, sonnolenza reale e non recitata, ripresa da webcam o telefono come la nostra. DAiSEE ha etichette di engagement, noia, confusione e frustrazione, non di fatica. NTHU-DDD è guida simulata, anche notturna a infrarossi: scenario diverso dal nostro. Solo dati nostri: 4 volti, fatica recitata, troppo pochi per addestrare | — (da misurare: F1 per persona in validazione, T14). Licenza RLDD non dichiarata: si cita arXiv 1904.07312 e lo diciamo tra i limiti |
| G1, prima di H0 | Il modello distingue solo **attento vs affaticato**; **distratto** viene dalle regole a soglie | Modello a 3 classi | RLDD non ha esempi di distrazione. Le regole su sguardo fuori schermo e volto assente sono già semplici e spiegabili | — |
| G1, prima di H0 | **1D-CNN** sulle finestre di feature | GRU; RandomForest come modello principale (resta come baseline opzionale, T17) | Addestramento più veloce su CPU, meno iperparametri, le convoluzioni nel tempo colgono pattern locali (ammiccamento, chiusura). La CNN l'abbiamo vista nel corso. La GRU costa più tempo, che oggi non c'è | — (da misurare: tempo di addestramento < 10 min su CPU, T11) |
| G1, prima di H0 | **Finestre di 3 s con passo 0,5 s** (circa 45 frame a 15 fps); etichetta = classe maggioritaria; escluse le finestre con più del 20% di frame "scarta" | Finestre da 1 s; finestre da 10 s | 1 s è troppo poco per vedere un ammiccamento lento o una chiusura. 10 s rende la demo lenta a reagire e dà meno finestre. Il passo di 0,5 s aggiorna lo stato due volte al secondo e moltiplica le finestre di training | — |
| G1, prima di H0 | **Regole con isteresi di 2 s**: un nuovo stato si mostra solo se dura almeno 2 s. La stessa isteresi vale per il modello (`Hysteresis` in `rules.py`) | Nessuna isteresi; media mobile sullo stato; isteresi di 5 s | Senza isteresi l'etichetta sfarfalla a ogni ammiccamento. 5 s rende la demo troppo lenta. Un'isteresi unica rende confrontabili regole e modello | — (da verificare recitando i 3 stati, T06) |
| G1, prima di H0 | **Il video non si salva mai su disco**: si salvano solo feature numeriche per frame (parquet). Registriamo solo i membri del gruppo, con consenso. I video RLDD si cancellano dopo l'estrazione | Salvare clip per etichettare dopo; registrare volontari esterni | Privacy e regole dell'hackathon (solo dati del gruppo). L'etichettatura si fa dal vivo da tastiera (`record.py`), quindi le clip non servono. I volontari della demo usano `--no-save` | Nel codice nessun `VideoWriter` né `imwrite`; le uniche scritture sono parquet di feature (`live.py`, `record.py`, `extract_rldd.py`) |
| G1, H0.75 (T07) | **Eval set** in `eval_set.md`: 4 membri, sessione `s1` di circa 8 min con 9 casi in due giri a ordine diverso, più casi limite luce scarsa (`s2`) e occhiali (`s3`): 13 casi in tutto. Pause etichettate `0` di 2 s tra un caso e l'altro. Numero principale = F1 macro sulle 3 classi in `s1`, per persona e poi media; i casi limite si riportano a parte | Etichettare anche le transizioni; casi limite dentro il numero principale; una sessione sola senza ripetizione | Le pause tolgono i frame ambigui e rendono ogni caso riconoscibile in valutazione. Il blocco "affaticato" inizia con gli sbadigli ed è seguito da "distratto", così il ritardo delle finestre di 60 s e 2 min non sporca "attento" (è un limite dichiarato). I casi limite separati non mescolano due domande diverse | — (scritto prima di qualunque registrazione) |
| G1, H1.3 (T10) | **Finestre del modello** in `src/dataset.py` (parametri in `config.yaml`, sezione `dataset`): ogni sessione ricampionata a 15 fps sui suoi timestamp, finestre di 45 step; ±1 s attorno ai cambi di etichetta e buchi della camera > 0,5 s contano come non etichettati; 16 canali con `ear_rel` (EAR / EAR calibrato) e `dyaw`/`dpitch` (rispetto ai primi 10 s), più `perclos` e `blinks_per_min`; z-score solo sul training, NaN → 0 dopo lo z-score; split GroupKFold per persona dentro RLDD | Finestre in numero di frame; EAR, yaw e pitch assoluti; solo le feature per frame | Gli fps cambiano tra RLDD (15), la webcam e il telefono: in frame la stessa finestra durerebbe tempi diversi. EAR assoluto e posa assoluta dipendono dalla persona e da dove sta la camera (RLDD ha angolazioni diverse dalle nostre). PERCLOS dà al modello il contesto di 60 s che 3 s da soli non vedono | Prova con dati finti a 10, 15 e 30 fps: finestre di 3 s in tutti i casi, nessuna finestra con due etichette, fold senza persone in comune, z-score senza NaN residui |
| G1, H1.6 (T11) | **1D-CNN e training** in `src/model.py` e `src/train.py` (iperparametri in `config.yaml`, sezione `model`): 3 blocchi Conv1d+BatchNorm+ReLU (32/64/64, kernel 5 = 0,33 s), pooling medio globale, dropout 0,3, 2 classi; CrossEntropy con pesi di classe, Adam; cross-validation per persona (GroupKFold) con z-score sul fold di training ed early stopping sulla F1 macro delle persone tenute fuori; modello finale su tutto RLDD per il numero mediano di epoche; checkpoint con pesi, canali e normalizzazione; `FatiguePredictor` per evaluate e live | GRU; validazione su finestre mescolate (persone in train e val); salvare il modello del fold migliore | Mescolare le finestre della stessa persona tra train e val gonfia i numeri. Il modello finale su tutte le persone usa più dati del fold migliore. Il checkpoint unico evita che live ed evaluate usino canali o normalizzazione diversi | Con etichette casuali per video la F1 sulle persone tenute fuori è 0,42–0,50 (caso): nessuna fuga tra persone. Un'epoca su 28.000 finestre = 4,5 s su CPU (portatile P4): limite di 6 min alla cross-validation, totale < 10 min. F1 su RLDD vero: T14 |
| G1, H1.8 (T15) | **Valutazione** in `src/evaluate.py`: 3 sistemi valutati a fine finestra come in live — classe più frequente; regole (TemporalState + RuleClassifier rifatti girare su tutto il file con la config corrente); regole + 1D-CNN (modello ogni 0,5 s sugli ultimi 3 s, distratto dalle regole vince, stessa isteresi di 2 s sullo stato combinato). Numero principale = F1 macro su `s1` per persona e media; matrici di confusione, % corrette per caso C01–C13, casi limite a parte. Scrive solo tra i marcatori di `risultati.md` | Usare le colonne dei segnali salvate in registrazione; valutare il modello su finestra singola senza isteresi; riscrivere tutto `risultati.md` | Le colonne salvate dipendono dalle soglie di quando si è registrato: rifacendo girare le regole, i numeri seguono la config che si mostra in demo. Senza isteresi il modello sarebbe avvantaggiato rispetto alle regole. Le spiegazioni scritte a mano non devono sparire a ogni esecuzione | Prova con `--synthetic`: righe 1 e 2 senza modello, riga 3 con il checkpoint finto; avvisi se un file non ha i 18 tratti o le etichette del protocollo; testo manuale di `risultati.md` conservato. Numeri veri: dopo T12 e T14 |
| G1 (T01) | **Camera della demo: iPhone con DroidCam via hotspot dell'iPhone** (`http://172.20.10.1:4747/video`); backend Windows **Media Foundation** (`use_dshow: false`) | Wi-Fi della scuola; DroidCam via USB; webcam del portatile; DirectShow | Il Wi-Fi della scuola isola i dispositivi: il PC non raggiunge il telefono (ping e porta 4747 falliscono). Sull'hotspot l'IP del telefono è fisso. Con DirectShow la webcam del portatile era limitata a ~10 fps anche a 640×480 | Stream 1280×720 a ~30 fps; `src.live` a ~30 fps col volto inquadrato (obiettivo ≥ 15). DirectShow 10 fps contro Media Foundation 30 fps |
| G1 (T06) | **Regole**: `distracted_face_absent_s` 3 → **1,5 s**, `hysteresis_s` 2 → **1,5 s**; invariati `distracted_offscreen_pct` 0,5, `fatigued_perclos` 0,15, `fatigued_yawns` 2. Isteresi di 1,5 s anche per il modello | Isteresi 1 s (+1 punto, più fragile); `distracted_offscreen_pct` 0,4; PERCLOS 0,2-0,3; accorciare le finestre di `temporal` | Registrazione di taratura etichettata da tastiera (~3 min recitando i 3 stati, solo feature, `data/tuning/`, fuori dall'eval set) e regole rigiocate offline su una griglia dei 5 parametri. Da attento il volto non è mai sparito più di 0,2 s e il PERCLOS non ha superato 0,10, quindi le soglie hanno margine. Il ritorno lento ad attento dopo la fatica (PERCLOS su 60 s, sbadigli su 2 min) è il limite già dichiarato in T07: non si tara dalle regole | Frame con lo stato giusto: 75,6% → 77,7% sulla stessa registrazione. Distratto (volto assente) scatta in 4,1 s invece di 6,1; 5 cambi di stato su 7 scene, nessuno sfarfallio. Dopo 48 s di fatica, 19 s di attento restano "affaticato" con ogni soglia |
| G1, H2 (T12) | **Registrazione guidata** `src/record_guided.py` al posto dell'operatore che preme i tasti: istruzioni a schermo, beep, etichette dalla scaletta di `eval_set.md`, pause di 3 s a `-1`; camera = iPhone con DroidCam per tutte le registrazioni | `src/record.py` con operatore e cronometro (provato su `p01`) | Nella prova con l'operatore la scaletta non è stata seguita: 8 tratti invece di 18, "attento" solo 68 s, nomi dei casi non ricostruibili. Con la scaletta automatica le etichette sono esatte e basta una persona | Prova manuale `p01`: 8 tratti, avviso del protocollo → spostata in `data/recordings_scartate/`. Prova guidata `p01_s1`: 18 tratti su 18, nessun avviso, 687 finestre (190 / 241 / 256), 32 fps, volto presente 86% (assente solo nei casi testa girata e alzati) |
|  |  |  |  |  |
|  |  |  |  |  |
|  |  |  |  |  |
|  |  |  |  |  |
|  |  |  |  |  |
|  |  |  |  |  |

Momenti in cui aggiungere una riga oggi: checkpoint 2 (soglie unite, `feature_columns()` congelato, T08), estrazione RLDD e cancellazione dei video (T09), addestramento (T14), checkpoint 3 con i numeri e l'eval set congelato (T15, T18), correzioni dopo il red team (T21).

## Cambiato dopo oggi

Una riga per ogni cosa cambiata tra la fotografia di stasera e il freeze. Metrica, baseline ed eval set restano quelli del checkpoint 3.

| Quando | Cosa abbiamo cambiato | Perché | Effetto sul numero (stesso eval set) |
| --- | --- | --- | --- |
|  |  |  |  |
|  |  |  |  |

## Uso dell'AI

Policy del docente: l'assistente è un copilota. Qui scriviamo per cosa l'abbiamo usato, cosa abbiamo controllato noi e come, e dove ha sbagliato.

### Per cosa l'abbiamo usata

| Chi | Strumento | Per cosa | Dove è finito |
| --- | --- | --- | --- |
| Gruppo | Assistente AI | Scrivere il file di contesto del progetto (decisioni, specifiche dei segnali, piano) | `FocusGuard_contesto.md` |
| Gruppo | Assistente AI | Codice di partenza, piano della giornata e un prompt per ogni task | `src/`, `config.yaml`, `planning/` |
| P4 | Claude Code | Confrontare il piano con le regole dell'hackathon (slide e dossier); controllare su PyPI l'API di MediaPipe; scrivere la bozza di questo registro | analisi in chat, `registro.md` |
| AndreaPighi | Claude Code | Bozza del protocollo e dei casi dell'eval set (T07), da rileggere e approvare nel gruppo | `eval_set.md` |
| AndreaPighi | Claude Code | `src/dataset.py` e sezione `dataset` di config.yaml (T10); verificato con `python -m src.dataset --synthetic` e controlli su tratti, etichette e fps | `src/dataset.py`, `config.yaml` |
| AndreaPighi | Claude Code | `src/model.py`, `src/train.py` e sezione `model` di config.yaml (T11); verificato con `--synthetic`, controllo con etichette casuali e misura dei tempi | `src/model.py`, `src/train.py`, `config.yaml` |
| AndreaPighi | Claude Code | `src/evaluate.py` (T15); verificato con `--synthetic`, con e senza modello, e sul mantenimento del testo di `risultati.md` | `src/evaluate.py` |
| AndreaPighi | Claude Code | `src/record_guided.py` (T12) e controllo di ogni registrazione rispetto al protocollo | `src/record_guided.py`, `eval_set.md` |
| Pietro (P4) | Antigravity | Download selettivo via HTTP Range dei video `0.*` e `10.*` del Fold 1 UTA-RLDD (T02); completamento `README.md` e checklist red team `planning/redteam_checklist.md` (T13) | `data/rldd_videos/` (gitignored), `README.md`, `planning/redteam_checklist.md` |
| Pietro (P4) | Antigravity | Baseline RandomForest su statistiche per finestra (`mean/std/min/max`) in `src/train_rf.py`, sezione `rf:` in `config.yaml` e riga `rules + RandomForest` in `src/evaluate.py`; verificato end-to-end con `--synthetic` (T17) | `src/train_rf.py`, `src/evaluate.py`, `config.yaml`, `README.md` |
| MassenzLorenzo | Claude Code | T01: diagnosi della camera (backend, fps, rete isolata). T06: script per rigiocare le regole su una registrazione etichettata e scegliere le soglie | `config.yaml` (sezioni `camera` e `rules`), righe T01 e T06 qui sopra |
|  |  |  |  |

### Cosa abbiamo controllato noi, e come

| Cosa | Come l'abbiamo controllato | Esito |
| --- | --- | --- |
| Che `mediapipe.solutions` non serva e che la Tasks API abbia ciò che usiamo | Pacchetto mediapipe 1.3.0 da PyPI, letto `face_landmarker.py` | Confermato |
| Che il video non venga mai scritto su disco | Ricerca nel codice di `VideoWriter`, `imwrite` e di tutte le scritture su file | Confermato: solo parquet di feature |
| Che ogni soglia sia in `config.yaml` | Da fare a ogni modifica di `src/` |  |
|  |  |  |

### Dove ha sbagliato

| Quando | Cosa ha proposto l'AI | Cosa c'era di sbagliato | Come ce ne siamo accorti |
| --- | --- | --- | --- |
|  |  |  |  |
|  |  |  |  |
