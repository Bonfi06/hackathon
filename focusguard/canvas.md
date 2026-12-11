# FocusGuard · Canvas di progetto

> Scritto **prima** di qualunque risultato: metrica, baseline ed eval set non si cambiano dopo il checkpoint 3.

| Voce | Contenuto |
|---|---|
| **Gruppo** | DenBOA |
| **Componenti** | Lorenzo Massenz · Edoardo Massafra · _(nome)_ · _(nome)_ — ruoli P1–P4 in [planning/piano_giornata.md](planning/piano_giornata.md) |
| **Problema in una frase** | Chi lavora o studia a lungo al PC non si accorge di quando perde l'attenzione o è troppo stanco: FocusGuard lo rileva dalla webcam e suggerisce una pausa. |
| **Chi lo userebbe** | Studenti e lavoratori da remoto durante sessioni lunghe al computer (studio, programmazione, smart working). |
| **Input** | Flusso video di una camera frontale (iPhone usato come webcam, oppure webcam del PC), elaborato in tempo reale e **mai salvato**. |
| **Output** | Stato corrente **attento / distratto / affaticato** aggiornato ogni ~0,5 s (con isteresi), segnali a schermo (EAR, ammiccamenti/min, PERCLOS, sguardo dentro/fuori), banner "fai una pausa"; a fine sessione le feature numeriche per il report. |

## Ambito

| Sa fare | Non sa fare (dichiarato) |
|---|---|
| Una persona alla volta, seduta davanti allo schermo, camera frontale, luce da interni | Più persone nell'inquadratura, occhiali da sole, volto molto coperto o in controluce |
| Distrazione **visibile**: sguardo/testa fuori dallo schermo, telefono, volto assente | Distrazione "mentale" con gli occhi sullo schermo (mind-wandering) |
| Segni di fatica: chiusure lente e prolungate degli occhi (PERCLOS), sbadigli, testa che cala | Diagnosi medica, misura clinica della sonnolenza, uso alla guida o in contesti di sicurezza |
| Funziona subito su un volontario (solo 10 s di calibrazione automatica) | Personalizzazione profonda sul singolo utente |

## Tecnica e dati

| Voce | Contenuto |
|---|---|
| **Tecnica del corso e perché** | **Deep learning su serie temporali: 1D-CNN** (attento vs affaticato) su finestre di 3 s di feature per frame estratte da **MediaPipe FaceLandmarker** (rete pre-addestrata usata come estrattore di caratteristiche). La fatica è un pattern **nel tempo** (ammiccamenti lenti, occhi che si socchiudono) che le soglie fisse colgono in modo grezzo; la 1D-CNN impara questi pattern, è veloce su CPU e ha pochi parametri, adatta a pochi dati. **Distratto** resta alle regole a soglie: è un segnale geometrico diretto (dove guardo), non serve impararlo. |
| **Dati — addestramento** | **UTA-RLDD** (Real-Life Drowsiness Dataset): 60 persone, sonnolenza **reale** autodichiarata (scala KSS), video ~10 min per stato. Usiamo un sottoinsieme (fold 1, video "0" = sveglio → attento, "10" = assonnato → affaticato; "5" escluso). Dai video estraiamo solo feature numeriche e poi **cancelliamo i video**. Nessuna licenza dichiarata: uso solo didattico, con citazione di Ghoddoosian et al., *A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection*, CVPRW 2019 (arXiv:1904.07312). |
| **Dati — valutazione** | Registrazioni dei **4 membri del gruppo** con `src/record.py`, etichettate dal vivo da tastiera, **solo feature numeriche**, con consenso esplicito. |
| **Metrica** | **F1 macro** su finestre da 3 s (passo 0,5 s), più accuracy e matrice di confusione; risultati **per persona** e media. |
| **Baseline** | 1) **Classe più frequente** (limite inferiore) · 2) **Regole a soglie** con isteresi (PERCLOS, sbadigli, chiusure prolungate, % fuori schermo). Il sistema finale (regole + 1D-CNN) deve battere entrambe. |
| **Eval set** | I 4 membri, ~6–8 min ciascuno, tutte e 3 le classi, con **almeno 10 casi con etichetta attesa** (protocollo in `eval_set.md`). **Mai usato** per addestrare né per tarare soglie; congelato al checkpoint 3. |

## Demo e rischi

| Voce | Contenuto |
|---|---|
| **Demo verticale** | camera → FaceLandmarker → feature per frame → segnali temporali → regole → **stato a schermo** (`python -m src.live`). Poi il modello si aggiunge con il tasto `m` (`b` = solo regole). |
| **Rischio più grosso** | **Fatica recitata e pochi volti**: nell'eval set la fatica è simulata (diversa da quella reale di RLDD) e le persone sono solo 4, quindi i numeri sono indicativi. **Mitigazione**: risultati per persona, almeno un caso di errore spiegato, limite dichiarato nel README. |
| **Rischi secondari** | Camera del telefono instabile in demo (piano B: webcam del PC + video di backup) · luce e occhiali che degradano EAR e iride · RLDD registrato con camere e angolazioni diverse dalle nostre. |
| **Privacy** | Il video non viene mai scritto su disco; si salvano solo numeri, in locale; si registrano solo membri del gruppo con consenso (`--no-save` per i volontari). |
