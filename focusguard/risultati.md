# FocusGuard · Risultati sull'eval set

Protocollo, metrica e baseline in `eval_set.md`. La parte tra i marcatori è generata da `python -m src.evaluate`; il resto si scrive a mano.

<!-- evaluate.py:start -->
Generato da `python -m src.evaluate` il 2026-12-11 15:07, commit `61ccfc0`, 4 file, 2775 finestre valutate, modelli: RF `fatigue_rf.joblib`, 1D-CNN `fatigue_cnn.pt`.

## Numero principale (sessione `s1`, 2775 finestre, 4 persone)

| Sistema | F1 macro (media per persona) | Accuracy | F1 macro (tutte le finestre) |
| --- | --- | --- | --- |
| classe più frequente (affaticato) | 0.180 | 0.369 | 0.180 |
| rules | 0.824 | 0.817 | 0.825 |
| rules + RandomForest | 0.773 | 0.773 | 0.778 |
| rules + 1D-CNN | 0.755 | 0.752 | 0.755 |

## F1 macro per persona

| Persona | Finestre | classe più frequente (affaticato) | rules | rules + RandomForest | rules + 1D-CNN |
| --- | --- | --- | --- | --- | --- |
| p01 | 687 | 0.181 | 0.841 | 0.705 | 0.826 |
| p02 | 696 | 0.179 | 0.698 | 0.663 | 0.665 |
| p03 | 696 | 0.179 | 0.911 | 0.904 | 0.820 |
| p04 | 696 | 0.179 | 0.846 | 0.818 | 0.711 |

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
| attento | 689 | 43 | 49 |
| distratto | 46 | 746 | 178 |
| affaticato | 0 | 191 | 833 |

**rules + RandomForest**

| vero \ predetto | attento | distratto | affaticato |
| --- | --- | --- | --- |
| attento | 566 | 45 | 170 |
| distratto | 44 | 746 | 180 |
| affaticato | 0 | 191 | 833 |

**rules + 1D-CNN**

| vero \ predetto | attento | distratto | affaticato |
| --- | --- | --- | --- |
| attento | 553 | 43 | 185 |
| distratto | 56 | 746 | 168 |
| affaticato | 40 | 195 | 789 |

## Per caso (sessione `s1`, % di finestre corrette)

| Caso | Atteso | Finestre | classe più frequente (affaticato) | rules | rules + RandomForest | rules + 1D-CNN |
| --- | --- | --- | --- | --- | --- | --- |
| C01 | attento | 392 | 0.000 | 0.977 | 0.829 | 0.811 |
| C02 | attento | 389 | 0.000 | 0.787 | 0.620 | 0.604 |
| C03 | distratto | 248 | 0.000 | 0.722 | 0.722 | 0.722 |
| C04 | distratto | 240 | 0.000 | 0.900 | 0.900 | 0.900 |
| C05 | distratto | 244 | 0.000 | 1.000 | 1.000 | 1.000 |
| C06 | distratto | 238 | 0.000 | 0.450 | 0.450 | 0.450 |
| C07 | affaticato | 392 | 1.000 | 0.901 | 0.901 | 0.857 |
| C08 | affaticato | 240 | 1.000 | 1.000 | 1.000 | 0.996 |
| C09 | affaticato | 392 | 1.000 | 0.612 | 0.612 | 0.546 |

## Casi limite (`s2` luce scarsa, `s3` occhiali): a parte, non entrano nel numero principale

Nessuna registrazione dei casi limite.

## Caso di errore da spiegare

Sistema `rules`, caso peggiore **C06** (atteso distratto): 45% di finestre corrette, l'errore più frequente è `affaticato`. La spiegazione va scritta a mano sotto, fuori dai marcatori.

<!-- evaluate.py:end -->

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

Sull'eval set i modelli addestrati su RLDD **peggiorano** le sole regole: F1 macro 0,824 (regole), 0,773 (regole + RandomForest), 0,755 (regole + 1D-CNN). Lo riportiamo così com'è: soglia del modello e combinazione non sono state toccate dopo aver visto questi numeri.

Cosa dicono le matrici di confusione:
1. **Distratto è identico** nei tre sistemi (746 finestre giuste), perché distratto lo decidono sempre le regole. La differenza sta tutta tra attento e affaticato.
2. **Il danno è sui falsi allarmi di fatica.** Le finestre attento predette affaticato passano da 49 (regole) a 170 (RF) e 185 (1D-CNN). I casi di lettura e lavoro al PC peggiorano: C01 da 98% a 83% / 81%, C02 da 79% a 62% / 60%.
3. **Sulla fatica i modelli non aggiungono nulla.** L'RF riconosce le stesse 833 finestre affaticato delle regole, la 1D-CNN ne riconosce meno (789). C09 resta il caso di fatica più difficile per tutti.

Ipotesi, non verificata: **cambio di dominio.** In cross-validation su RLDD la 1D-CNN fa 0,763 e l'RF 0,579 (vedi `registro.md`, T14). RLDD però è sonnolenza vera, registrata a casa con webcam diverse; il nostro eval set è fatica recitata, ripresa dall'iPhone (DroidCam) in aula. Il modello sembra leggere come "stanco" anche la lettura con lo sguardo in basso e la poca mobilità di chi è concentrato.

Conseguenza per la demo: le **regole** restano il sistema principale (tasto `b`), **regole + 1D-CNN** (tasto `m`) si mostra come confronto. Una soglia diversa per il modello andrebbe scelta su dati nostri fuori dall'eval set, non su questi numeri.

## Limiti emersi

Da scrivere.
