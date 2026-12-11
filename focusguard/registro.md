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
| G1 (T01) | **Camera della demo: iPhone con DroidCam via hotspot dell'iPhone** (`http://172.20.10.1:4747/video`); backend Windows **Media Foundation** (`use_dshow: false`) | Wi-Fi della scuola; DroidCam via USB; webcam del portatile; DirectShow | Il Wi-Fi della scuola isola i dispositivi: il PC non raggiunge il telefono (ping e porta 4747 falliscono). Sull'hotspot l'IP del telefono è fisso. Con DirectShow la webcam del portatile era limitata a ~10 fps anche a 640×480 | Stream 1280×720 a ~30 fps; `src.live` a ~30 fps col volto inquadrato (obiettivo ≥ 15). DirectShow 10 fps contro Media Foundation 30 fps |
| G1 (T06) | **Regole**: `distracted_face_absent_s` 3 → **1,5 s**, `hysteresis_s` 2 → **1,5 s**; invariati `distracted_offscreen_pct` 0,5, `fatigued_perclos` 0,15, `fatigued_yawns` 2. Isteresi di 1,5 s anche per il modello | Isteresi 1 s (+1 punto, più fragile); `distracted_offscreen_pct` 0,4; PERCLOS 0,2-0,3; accorciare le finestre di `temporal` | Registrazione di taratura etichettata da tastiera (~3 min recitando i 3 stati, solo feature, `data/tuning/`, fuori dall'eval set) e regole rigiocate offline su una griglia dei 5 parametri. Da attento il volto non è mai sparito più di 0,2 s e il PERCLOS non ha superato 0,10, quindi le soglie hanno margine. Il ritorno lento ad attento dopo la fatica (PERCLOS su 60 s, sbadigli su 2 min) è il limite già dichiarato in T07: non si tara dalle regole | Frame con lo stato giusto: 75,6% → 77,7% sulla stessa registrazione. Distratto (volto assente) scatta in 4,1 s invece di 6,1; 5 cambi di stato su 7 scene, nessuno sfarfallio. Dopo 48 s di fatica, 19 s di attento restano "affaticato" con ogni soglia |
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
