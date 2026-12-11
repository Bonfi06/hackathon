# FocusGuard · Risultati sull'eval set

Protocollo, metrica e baseline in `eval_set.md`. La parte tra i marcatori è generata da `python -m src.evaluate`; il resto si scrive a mano.

<!-- evaluate.py:start -->
Generato da `python -m src.evaluate` il 2026-12-11 14:46, commit `2d85d17`, 4 file, 2775 finestre valutate, modelli: nessuno.

## Numero principale (sessione `s1`, 2775 finestre, 4 persone)

| Sistema | F1 macro (media per persona) | Accuracy | F1 macro (tutte le finestre) |
| --- | --- | --- | --- |
| classe più frequente (affaticato) | 0.180 | 0.369 | 0.180 |
| rules | 0.824 | 0.817 | 0.825 |

## F1 macro per persona

| Persona | Finestre | classe più frequente (affaticato) | rules |
| --- | --- | --- | --- |
| p01 | 687 | 0.181 | 0.841 |
| p02 | 696 | 0.179 | 0.698 |
| p03 | 696 | 0.179 | 0.911 |
| p04 | 696 | 0.179 | 0.846 |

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

## Per caso (sessione `s1`, % di finestre corrette)

| Caso | Atteso | Finestre | classe più frequente (affaticato) | rules |
| --- | --- | --- | --- | --- |
| C01 | attento | 392 | 0.000 | 0.977 |
| C02 | attento | 389 | 0.000 | 0.787 |
| C03 | distratto | 248 | 0.000 | 0.722 |
| C04 | distratto | 240 | 0.000 | 0.900 |
| C05 | distratto | 244 | 0.000 | 1.000 |
| C06 | distratto | 238 | 0.000 | 0.450 |
| C07 | affaticato | 392 | 1.000 | 0.901 |
| C08 | affaticato | 240 | 1.000 | 1.000 |
| C09 | affaticato | 392 | 1.000 | 0.612 |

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

## Limiti emersi

Da scrivere.
