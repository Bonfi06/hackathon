# FocusGuard · Risultati sull'eval set

Protocollo, metrica e baseline in `eval_set.md`. La parte tra i marcatori è generata da `python -m src.evaluate`; il resto si scrive a mano.

<!-- evaluate.py:start -->
Generato da `python -m src.evaluate` il 2026-12-11 17:34, commit `ee392ae`, 5 file, 2873 finestre valutate, modelli: RF LOPO `fatigue_rf_without_{participant}.joblib`, 1D-CNN LOPO `fatigue_cnn_without_{participant}.pt`.

## Numero principale (sessione `s1`, 2775 finestre, 4 persone)

| Sistema | F1 macro (media per persona) | IC 95% (bootstrap) | min–max per persona | Accuracy | F1 macro (tutte le finestre) |
| --- | --- | --- | --- | --- | --- |
| classe più frequente (affaticato) | 0.180 | 0.172–0.187 | 0.179–0.181 | 0.369 | 0.180 |
| rules | 0.901 | 0.833–0.960 | 0.825–0.975 | 0.899 | 0.900 |
| rules + RandomForest (RLDD + dev) | 0.901 | 0.833–0.962 | 0.825–0.975 | 0.899 | 0.900 |
| rules + 1D-CNN (RLDD + dev) | 0.868 | 0.797–0.933 | 0.794–0.940 | 0.867 | 0.866 |

## Differenza rispetto alle regole (bootstrap appaiato)

1000 ricampionamenti a blocchi: le persone con reinserimento, poi i casi di ogni persona, classe per classe (le finestre di un caso restano insieme perché si sovrappongono). Con solo 4 persone l'intervallo è indicativo. Se l'intervallo della differenza contiene lo 0, la differenza non è dimostrata.

| Sistema | Differenza F1 (sistema − regole) | IC 95% | Ricampionamenti in cui batte le regole |
| --- | --- | --- | --- |
| classe più frequente (affaticato) | -0.721 | -0.781 / -0.653 | 0% |
| rules + RandomForest (RLDD + dev) | +0.000 | -0.010 / +0.013 | 44% |
| rules + 1D-CNN (RLDD + dev) | -0.032 | -0.069 / -0.002 | 2% |

## F1 macro per persona

| Persona | Finestre | classe più frequente (affaticato) | rules | rules + RandomForest (RLDD + dev) | rules + 1D-CNN (RLDD + dev) |
| --- | --- | --- | --- | --- | --- |
| p01 | 687 | 0.181 | 0.926 | 0.938 | 0.921 |
| p02 | 696 | 0.179 | 0.825 | 0.825 | 0.818 |
| p03 | 696 | 0.179 | 0.878 | 0.866 | 0.794 |
| p04 | 696 | 0.179 | 0.975 | 0.975 | 0.940 |

## Matrici di confusione (righe = vero, colonne = predetto)

**classe più frequente (affaticato)**

| vero \ predetto | attento | distratto | affaticato |
| --- | --- | --- | --- |
| attento | 0 | 0 | 781 |
| distratto | 0 | 0 | 970 |
| affaticato | 0 | 0 | 1024 |

**rules**

| vero \ predetto | attento | distratto | affaticato |
| --- | --- | --- | --- |
| attento | 723 | 44 | 14 |
| distratto | 49 | 879 | 42 |
| affaticato | 40 | 90 | 894 |

**rules + RandomForest (RLDD + dev)**

| vero \ predetto | attento | distratto | affaticato |
| --- | --- | --- | --- |
| attento | 731 | 44 | 6 |
| distratto | 49 | 879 | 42 |
| affaticato | 48 | 90 | 886 |

**rules + 1D-CNN (RLDD + dev)**

| vero \ predetto | attento | distratto | affaticato |
| --- | --- | --- | --- |
| attento | 734 | 44 | 3 |
| distratto | 75 | 879 | 16 |
| affaticato | 142 | 90 | 792 |

## Per caso (sessione `s1`, % di finestre corrette)

| Caso | Atteso | Finestre | classe più frequente (affaticato) | rules | rules + RandomForest (RLDD + dev) | rules + 1D-CNN (RLDD + dev) |
| --- | --- | --- | --- | --- | --- | --- |
| C01 | attento | 392 | 0.000 | 1.000 | 1.000 | 1.000 |
| C02 | attento | 389 | 0.000 | 0.851 | 0.871 | 0.879 |
| C03 | distratto | 248 | 0.000 | 0.843 | 0.843 | 0.843 |
| C04 | distratto | 240 | 0.000 | 0.996 | 0.996 | 0.996 |
| C05 | distratto | 244 | 0.000 | 1.000 | 1.000 | 1.000 |
| C06 | distratto | 238 | 0.000 | 0.786 | 0.786 | 0.786 |
| C07 | affaticato | 392 | 1.000 | 0.829 | 0.829 | 0.773 |
| C08 | affaticato | 240 | 1.000 | 1.000 | 1.000 | 0.904 |
| C09 | affaticato | 392 | 1.000 | 0.839 | 0.819 | 0.694 |

## Latenza (T26): secondi dall'inizio del caso allo stato giusto

Mediana dei secondi tra il bip che apre il caso e il primo frame in cui lo stato stabile è quello atteso, solo per i casi la cui classe è diversa da quella del caso prima (tra parentesi quanti; "mai" = stato mai raggiunto nel caso). Comprende il tempo di reazione di chi recita e l'isteresi di 1.5 s.

| Sistema | attento | distratto | affaticato |
| --- | --- | --- | --- |
| rules | 7.4 s (4) | 4.1 s (8) | 4.6 s (8) |
| rules + RandomForest (RLDD + dev) | 7.4 s (4) | 4.1 s (8) | 4.6 s (8) |
| rules + 1D-CNN (RLDD + dev) | 7.4 s (4) | 4.1 s (8) | 4.6 s (8) |

| Caso | Atteso | rules | rules + RandomForest (RLDD + dev) | rules + 1D-CNN (RLDD + dev) |
| --- | --- | --- | --- | --- |
| C02 | attento | 7.4 s (4) | 7.4 s (4) | 7.4 s (4) |
| C03 | distratto | 5.6 s (4) | 5.6 s (4) | 5.6 s (4) |
| C04 | distratto | 3.5 s (4) | 3.5 s (4) | 3.5 s (4) |
| C09 | affaticato | 4.6 s (8) | 4.6 s (8) | 4.6 s (8) |

## Casi limite (`s2` luce scarsa, `s3` occhiali): a parte, non entrano nel numero principale

| Caso | Atteso | Finestre | classe più frequente (affaticato) | rules | rules + RandomForest (RLDD + dev) | rules + 1D-CNN (RLDD + dev) |
| --- | --- | --- | --- | --- | --- | --- |
| C12 | attento | 49 | 0.000 | 1.000 | 1.000 | 1.000 |
| C13 | affaticato | 49 | 1.000 | 1.000 | 1.000 | 1.000 |

## Caso di errore da spiegare

Sistema `rules + RandomForest (RLDD + dev)`, caso peggiore **C06** (atteso distratto): 79% di finestre corrette, l'errore più frequente è `attento`. La spiegazione va scritta a mano sotto, fuori dai marcatori.

<!-- evaluate.py:end -->

## Come è cambiato il numero (stesso eval set, regole)

Ogni modifica è stata scelta su dati di taratura o sul dev set (`aula_2`), poi misurata **una volta** sull'eval set. Dettagli e alternative in `registro.md`.

| Dopo | Dev set | Eval set | Cosa è cambiato sull'eval set |
| --- | --- | --- | --- |
| Checkpoint 3 | 0,807 | **0,824** | — |
| T35 (testa caduta a occhi chiusi) | 0,807 | 0,824 | C09 invariato (61%) |
| T37 (sbadiglio: conta fuori schermo solo la testa girata) | 0,871 | 0,864 | C09 61% → 93% |
| T38 (memoria degli sbadigli da 120 a 60 s) | 0,871 | 0,864 | nessuno (cambia solo l'uso reale: il rosso dopo gli sbadigli dura al massimo 60 s) |
| T30 (fuori schermo continuo > 2 s = distratto) | 0,890 | **0,879** | C03 72% → 81%, C04 90% → 97%, C06 45% → 53%; distratto in 5,6 s invece di 6,5 s; C09 93% → 91% |
| T28 (eyeLookDown ed eyeBlink relativi alla calibrazione) | 0,891 | **0,882** | p01 0,873 → 0,903, p03 0,932 → 0,912; C04 97% → 99,6%; distratto in 4,5 s invece di 5,6 s |
| T29 (occhio socchiuso che guarda in basso = fuori schermo, non chiuso) | 0,917 | **0,901** | C06 53% → 79%, C02 79% → 85%; costo sulla fatica: C07 88% → 83%, C09 91% → 84%, affaticato in 4,6 s invece di 2,1 s |

**Modelli dopo T31** (RLDD + dev set, un modello per persona addestrato senza di lei, leave-one-person-out): regole + RF 0,827 → **0,826**, regole + 1D-CNN 0,775 → **0,752**. Sul dev set lo stesso schema migliorava (RF +0,014, 1D-CNN +0,023), sull'eval set no: la 1D-CNN aggiunge falsi allarmi sugli attenti (257 → 281 finestre) e perde finestre di fatica (19 → 64). Con 4 persone il segno del miglioramento può cambiare da un set all'altro: aggiungere la nostra fatica recitata non basta a chiudere il divario con le regole, che ora è dimostrato anche per la 1D-CNN (differenza −0,127, IC −0,217 / −0,068).

**Combinazione regole + modello (T32).** Fino a T31 il modello sostituiva le regole su attento/affaticato (`replace`). Sul dev set abbiamo provato 4 modi × soglie 0,5–0,95 (`and`, `or`, `confident`, `replace`): **nessuno batte le regole** (0,890); il meno dannoso è `and` con soglia 0,5 (affaticato solo se regole **e** modello sono d'accordo: il modello può solo togliere un affaticato delle regole), 1D-CNN 0,875 e RF 0,885. Rilancio sull'eval set con `and`: regole + RF 0,826 → **0,879** (differenza −0,001, in pratica il RF non contraddice mai le regole), regole + 1D-CNN 0,752 → **0,857** (differenza −0,022, IC −0,067 / +0,002: toglie un po' di fatica vera a p03, 0,932 → 0,846). Conclusione: con i dati che abbiamo il modello non aggiunge informazione alle regole; nella demo il tasto `m` ora usa la stessa combinazione `and`.

Con T37 + T30 anche i sistemi con modello salgono (regole + RF 0,827, regole + 1D-CNN 0,775), perché distratto lo decidono le regole; la differenza rispetto alle regole resta la stessa (−0,052 e −0,104).

## Numero finale (T34): checkpoint 3 → fine settimana

Rilancio finale sul main `ee392ae` (stesso eval set congelato: 4 persone, `s1`, 2775 finestre): numeri identici a quelli dopo T29.

| | Checkpoint 3 | Finale |
| --- | --- | --- |
| **Regole, F1 macro (media per persona)** | 0,824 (IC 0,725–0,904) | **0,901** (IC 0,833–0,960) |
| Regole, accuracy | 0,818 | 0,899 |
| p01 / p02 / p03 / p04 | 0,841 / 0,699 / 0,911 / 0,846 | 0,926 / **0,825** / 0,878 / 0,975 |
| Persone con F1 ≥ 0,80 | 3 su 4 | **4 su 4** |
| Regole + RandomForest | 0,773 (diff −0,051) | 0,901 (diff 0,000) |
| Regole + 1D-CNN | 0,755 (diff −0,069) | 0,868 (diff −0,032, IC −0,069 / −0,002) |
| Classe più frequente | 0,180 | 0,180 |
| Latenza regole: attento / distratto / affaticato | 8,6 / 6,5 / 2,1 s | **7,4 / 4,1** / 4,6 s |

Per caso, regole: C01 98% → 100%, C02 79% → 85%, C03 72% → 84%, C04 90% → 99,6%, C05 100%, **C06 45% → 79%**, C07 90% → 83%, C08 100%, **C09 61% → 84%**.

Cosa diciamo:
1. **Successo minimo raggiunto meglio di prima:** stato atteso nell'89,9% delle finestre e tutte e 4 le persone sopra 0,80 (al checkpoint 3 p02 era a 0,699).
2. **Successo del modello non raggiunto:** nessun modello batte le regole. Con la combinazione `and` (T32) il RandomForest pareggia (differenza 0,000) perché in pratica non contraddice le regole; la 1D-CNN resta sotto (−0,032, intervallo tutto sotto lo 0). La demo usa le regole.
3. **Da dove viene il guadagno:** tutto dalle regole, scelte sul dev set o dal vivo e misurate una volta per modifica: T37 sbadigli (+0,040), T30 distratto più rapido (+0,015), T28 calibrazione (+0,003), T29 occhi socchiusi verso il basso (+0,019). Vedi la tabella sopra.
4. **Cosa abbiamo pagato:** la fatica recitata C07 scende da 90% a 83% e l'affaticato arriva in 4,6 s invece di 2,1 s (effetto di T29 sull'eval set, non visto sul dev set); p03 scende da 0,911 a 0,878.
5. **Quanto fidarsi:** 4 persone del gruppo, fatica recitata, le stesse persone hanno tarato le regole (su dati diversi dall'eval set) e l'eval set è stato rilanciato più di dieci volte durante la settimana, una per modifica, senza mai tararci sopra. Il numero può essere ottimista per un estraneo.

## Caso di errore spiegato

**C06, guardare il telefono sul tavolo muovendo solo gli occhi (atteso: distratto).** Le regole lo classificano giusto solo nel 45% delle finestre: quasi tutto il resto diventa **affaticato**.

Segnali medi nei frame del caso, sulle 4 persone (colonne ricalcolate con la config corrente):

| Caso | occhi "chiusi" | fuori schermo | PERCLOS a fine caso | `eyeLookDown` medio |
| --- | --- | --- | --- | --- |
| C01 lettura (attento) | 1% | 1% | 0,02 | 0,23 |
| C03 telefono, testa bassa (distratto) | 10% | 80% | 0,13 | 0,47 |
| **C06 telefono, solo occhi (distratto)** | **36%** | **36%** | **0,29** | **0,58** |
| C07 ammiccamenti lenti (affaticato) | 35% | 16% | 0,32 | 0,44 |

Perché succede:
1. Guardando in basso con i soli occhi le palpebre si abbassano: l'EAR scende sotto la soglia calibrata e il 36% dei frame conta come "occhi chiusi", quanto nella fatica recitata (C07, 35%).
2. Con la testa ferma né yaw né pitch superano le soglie; resta solo la blendshape `eyeLookDown`, che in media vale 0,58 contro una soglia di 0,55: solo il 36% dei frame risulta "fuori schermo", sotto il 50% sugli ultimi 10 s che serve per **distratto**.
3. Intanto il PERCLOS arriva a 0,29 (soglia 0,15) e le "chiusure prolungate" scattano: vince **affaticato**.

La correzione della T05 (sguardo in basso = fuori schermo) risolve il caso con la testa bassa (C03, 72% corretto), non quello con i soli occhi. Per l'EAR, "occhi rivolti in basso" e "occhi socchiusi per la stanchezza" sono quasi la stessa geometria: è un limite del segnale, non solo di una soglia. Una correzione (per esempio non contare nel PERCLOS i frame con sguardo in basso) va provata fuori dall'eval set, che non si usa per tarare.

## Perché regole + modello non battono le regole

**Checkpoint 3 (modelli di T14, 16 canali):** sull'eval set i modelli addestrati su RLDD **peggiorano** le sole regole: F1 macro 0,824 (regole), 0,773 (regole + RandomForest), 0,755 (regole + 1D-CNN). Soglia del modello e combinazione non sono state toccate dopo aver visto questi numeri.

Cosa dicevano le matrici di confusione:
1. **Distratto è identico** in tutti i sistemi (746 finestre giuste), perché distratto lo decidono sempre le regole. La differenza sta tutta tra attento e affaticato.
2. **Il danno è sui falsi allarmi di fatica.** Le finestre attento predette affaticato passavano da 49 (regole) a 170 (RF) e 185 (1D-CNN). C01 da 98% a 83% / 81%, C02 da 79% a 62% / 60%.
3. **Sulla fatica i modelli non aggiungono nulla.** L'RF riconosce le stesse finestre affaticato delle regole, la 1D-CNN qualcuna in meno.

Diagnosi (T15, canali spenti uno alla volta): nei falsi allarmi pesavano palpebre basse e sguardo in basso (`bs_eyeBlinkLeft`, `bs_eyeLookDownLeft`, `ear_rel`, `dpitch`), quasi solo l'occhio sinistro. Leggendo o scorrendo una pagina gli occhi scendono: in RLDD quel movimento c'è quasi solo nella sonnolenza. Ipotesi principale: **cambio di dominio** tra RLDD (sonnolenza vera, a casa) e la nostra fatica recitata ripresa dall'iPhone.

**Dopo T27 (canali sinistra/destra mediati, 14 canali, modelli riaddestrati):** RF 0,773 → **0,774**, 1D-CNN 0,755 → **0,721** sull'eval set; sul dev set (T24) RF 0,724 → 0,733, 1D-CNN 0,737 → 0,706. La simmetria toglie la scorciatoia sull'occhio sinistro ma non i falsi allarmi: per la 1D-CNN le finestre attento predette affaticato salgono da 185 a 259, e **p02 crolla** (0,437 sull'eval set, 0,480 sul dev set), quindi il problema è il dominio, non solo l'asimmetria.

**Incertezza (T25).** Con 4 persone gli intervalli al 95% sono larghi (regole 0,725–0,904) e si sovrappongono. Il confronto giusto però è la **differenza appaiata**, calcolata sugli stessi ricampionamenti: regole + RF −0,051 (−0,131 / −0,012) e regole + 1D-CNN −0,103 (−0,224 / +0,002). L'RF peggiora le regole in modo netto; la 1D-CNN quasi certamente, ma l'intervallo tocca lo 0. Sul dev set entrambe le differenze restano sotto lo 0. Non possiamo dire che le regole siano "buone per chiunque": tra persone si va da 0,699 a 0,911.

Conseguenza per la demo: le **regole** restano il sistema principale (tasto `b`), **regole + 1D-CNN** (tasto `m`) si mostra come confronto. Soglia e combinazione del modello si scelgono sul dev set (T32), non su questi numeri.

## Come leggere la latenza (T26)

- **Distratto arrivava dopo 6,5 s** (C04 girarsi 6,5 s, C03 telefono 8,3 s): era il ritardo della regola sul 50% di frame fuori schermo negli ultimi 10 s, più 1,5 s di isteresi. Con T30 (fuori schermo continuo per più di 2 s) scende a **5,6 s** (C04 3,6 s, C03 7,1 s); sul dev set da 6,5 a 3,5 s.
- **Il ritorno ad attento è lento** (8,6 s con le regole, 11–13 s con i modelli): dopo una distrazione la finestra di 10 s deve svuotarsi, e i modelli aggiungono falsi allarmi di fatica.
- **Il ritorno ad attento dopo la fatica non è nel protocollo** (dopo la fatica viene sempre distratto). Misurato sul dev set attaccando a ogni caso 90 s di lettura (C01) della stessa persona: prima di T39 il rosso restava 40–50 s (PERCLOS e sbadigli su 60 s); con T39 (`fatigued_recovery_s` = 10 s) torna verde in circa 10 s. Dettagli nel registro.
- **La latenza conta solo la prima volta** che lo stato è giusto: prima di T37, in C09 le regole arrivavano ad affaticato dopo 2,1 s ma poi lo perdevano (61% di finestre corrette) perché vinceva distratto; con T37 il 91–93% delle finestre è corretto. Latenza e percentuale per caso vanno lette insieme.

## Limiti emersi

- **Telefono guardato solo con gli occhi (C06, 53% corretto dopo T30, era 45%):** a testa ferma l'abbassamento delle palpebre fa scendere l'EAR come negli occhi socchiusi per stanchezza (36% di frame "chiusi"), mentre `eyeLookDown` medio (0,58) supera di poco la soglia (0,55). È un limite del segnale EAR, non solo di taratura.
- **Sbadigli e testa che cala (C09, 61% al checkpoint 3, 91% dopo T37 + T30):** durante lo sbadiglio la testa arretra fino a superare `offscreen_pitch_deg` (20°) e vinceva `distratto`. T35 copre l'addormentamento con testa chinata oltre 22° per ≥2 s a occhi chiusi; T37 fa contare come fuori schermo solo la testa girata durante e subito dopo uno sbadiglio (`yawn_grace_s`); se la testa cade abbastanza da perdere il volto, scatta comunque `distratto` (volto assente).
- **Transizione rapida verso il telefono:** abbassando lo sguardo l'EAR scende 0,6–0,8 s prima che la testa si inclini, potendo far scattare `long_closure_s` (0,5 s) e un falso `affaticato` temporaneo (previsto l'intervento T36).
- **Cambio di dominio dei modelli addestrati su RLDD:** sia la 1D-CNN sia il RandomForest generalizzano bene dentro UTA-RLDD (CV per persona 0,763 / 0,579 a 16 canali; 0,717 / 0,585 a 14 canali simmetrici), ma su eval set e dev set peggiorano le regole (dopo T37 + T30: `rules` 0,879 vs `rules+RF` 0,827 e `rules+1D-CNN` 0,775) per falsi allarmi su `attento` (in particolare lettura e scroll con sguardo basso, con forte calo su `p02` a 0,437). Anche dopo aver tolto l'asimmetria L/R (T27), il divario rimane: la causa principale è il cambio di dominio tra RLDD (sonnolenza reale a casa) e fatica recitata in aula con iPhone.
- **Campione piccolo e variabilità tra persone (T25):** solo 4 membri del gruppo, con fatica recitata e soglie tarate dalle stesse persone (fuori dall'eval set). Le prestazioni delle regole variano da 0,797 a 0,932 tra persone (al checkpoint 3: 0,699–0,911), IC 95% bootstrap 0,810–0,939: i numeri sono indicativi e non garantiscono lo stesso livello su estranei.
- **Casi limite e scenari non misurati:** `s2` (luce scarsa) non è registrata per decisione del gruppo (aula non oscurabile, demo con la luce); `s3` (occhiali) è registrata solo da p04 (T33: regole al 100% su C12 e C13, a parte rispetto al numero principale); `offscreen_gaze_h` (0,18) è al limite per lo sguardo laterale a testa ferma; l'ordine dei casi in `s1` evita l'effetto coda di PERCLOS (60 s) e sbadigli (60 s da T38) nel ritorno ad `attento`. Lo scambio di red team inter-gruppo non si è svolto nella prima giornata: i limiti sopra derivano da eval set congelato, dev set separato (`aula_2`) e prove dal vivo di stress-test.
