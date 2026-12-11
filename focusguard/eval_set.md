# FocusGuard · Eval set (gruppo DenBOA)

> Scritto **prima** di qualunque risultato. Protocollo, casi, metrica e regole di esclusione **non si cambiano dopo il checkpoint 3**.
> L'eval set non si usa mai per addestrare il modello né per tarare le soglie.

## Cosa contiene

- **Chi**: i 4 membri del gruppo (`p01`–`p04`), solo con consenso esplicito. Nessun esterno.
- **Cosa si salva**: solo feature numeriche per frame (`src/record.py` → `data/recordings/<id>_<sessione>.parquet`). Mai video, mai immagini.
- **Sessioni per persona**:
  - `s1`: protocollo principale, circa 8 minuti, casi C01–C09 ripetuti in due giri con ordine diverso. **È la base del numero principale.**
  - `s2`: caso limite "luce scarsa" (C10, C11), circa 1,5 minuti.
  - `s3`: caso limite "occhiali" (C12, C13), circa 1,5 minuti, per chi porta occhiali da vista (vedi sotto).

## Consenso e registrazioni

Il consenso si chiede a voce prima di registrare e si segna qui. Chi lo ritira fa cancellare i propri file. Il nome non compare nei file di dati.

| ID | Consenso (sì, ora) | Occhiali da vista | s1 | s2 | s3 | Note |
| --- | --- | --- | --- | --- | --- | --- |
| p01 | sì | sì, anche in `s1` | ✅ 18/18 tratti | non registrabile in aula | — (già con occhiali in `s1`) | `s1` registrata con gli occhiali da vista, che p01 porta sempre |
| p02 | sì | no | ✅ 18/18 tratti | non registrabile in aula | — (non porta occhiali) |  |
| p03 | sì | sì, anche in `s1` | ✅ 18/18 tratti | non registrabile in aula | — (già con occhiali in `s1`) | `s1` registrata con gli occhiali da vista, che p03 porta sempre |
| p04 | sì | no (ne ha un paio, di solito non li porta) | ✅ 18/18 tratti | non registrata (decisione del gruppo, T33) | ✅ 2/2 tratti (T33, 11/12) | `s3` con i propri occhiali da vista, stessa camera (iPhone + DroidCam); 79 s, volto 100%, nessun buco oltre 1 s |

## Allestimento (uguale per tutti)

- Stesso portatile e stessa camera per tutte e 4 le persone, camera sopra lo schermo, viso a 50–70 cm, luce normale della stanza.
- Una sola persona nell'inquadratura.
- Il telefono del partecipante è sul tavolo, a destra della tastiera.
- A schermo c'è un testo da leggere, lo stesso per tutti (per esempio una voce di Wikipedia).
- Camera usata per tutte le registrazioni: iPhone con DroidCam via hotspot (`--source http://172.20.10.1:4747/video`), app in primo piano e schermo sempre acceso.

## Come si etichetta

Si registra con **`src/record_guided.py`**: lo schermo dice al partecipante cosa fare e le etichette le mette il programma seguendo la scaletta. L'operatore non serve.

- Prima 10 s di conto alla rovescia (non si registra niente), poi **10 s di calibrazione** automatica: il partecipante guarda lo schermo con gli occhi aperti (righe a `-1`, non etichettate).
- Ogni caso dura esattamente quanto scritto nella tabella, con l'etichetta del caso. **Tra un caso e l'altro c'è una pausa di 3 s etichettata `-1`**, in cui il partecipante legge l'istruzione successiva e cambia azione (posa il telefono, si risiede, ecc.). Un beep acuto segna l'inizio di un caso, uno basso la pausa. Così:
  - i frame di transizione, ambigui, non vengono valutati;
  - ogni caso è un tratto di etichetta separato da `-1`, e in valutazione l'ordine dei tratti dice di quale caso si tratta.
- L'etichetta è lo stato che il partecipante sta recitando. Il ritardo del sistema nel cambiare stato conta come errore, come in uso reale.
- Se qualcosa va storto (risata, starnuto, qualcuno entra nell'inquadratura) si interrompe con `q` e si rifà la sessione intera con `--overwrite`.

Nota: la prima prova di `p01` è stata fatta con `src/record.py` e i tasti premuti da un operatore. Non ha seguito la scaletta (8 tratti invece di 18), quindi è stata spostata in `data/recordings_scartate/` e non entra nella valutazione. Da lì si è passati alla registrazione guidata.

## I casi

| Caso | Classe attesa | Cosa fa il partecipante | Durata | Cosa mette alla prova |
| --- | --- | --- | --- | --- |
| C01 | attento | Legge il testo a schermo, ammiccamenti normali | 30 s | Il caso base: nessun falso allarme |
| C02 | attento | Scorre una pagina con il mouse guardando lo schermo, piccoli movimenti della testa | 30 s | Movimenti normali che non devono contare come distrazione |
| C03 | distratto | Prende il telefono e lo usa, testa abbassata | 20 s | Posa della testa e sguardo in basso |
| C04 | distratto | Gira la testa di lato come per parlare con qualcuno | 20 s | Yaw oltre la soglia |
| C05 | distratto | Si alza ed esce dall'inquadratura | 20 s | Volto assente per più di 1,5 s (`rules.distracted_face_absent_s`) |
| C06 | distratto | Guarda il telefono appoggiato sul tavolo **solo con gli occhi**, testa ferma | 20 s | **Difficile**: solo iride e blendshape `eyeLookDown` |
| C07 | affaticato | Ammiccamenti lenti (0,5–1 s) e occhi socchiusi | 30 s | EAR e PERCLOS |
| C08 | affaticato | Chiusure prolungate di 1–2 s ogni 4–5 s | 20 s | Chiusura prolungata recente |
| C09 | affaticato | Due sbadigli (bocca scoperta, senza mano davanti) e, tra uno e l'altro, la testa che cala lentamente | 30 s | MAR, sbadigli, calo della testa |
| C10 | attento | **Luce scarsa**: luce della stanza spenta, solo lo schermo acceso; legge il testo | 30 s | **Caso limite**: landmark e EAR con poca luce |
| C11 | affaticato | **Luce scarsa**: ammiccamenti lenti e chiusure prolungate | 30 s | **Caso limite**: la fatica si vede ancora al buio? |
| C12 | attento | **Occhiali da vista**: legge il testo | 30 s | **Caso limite**: riflessi sulle lenti, iride |
| C13 | affaticato | **Occhiali da vista**: ammiccamenti lenti e chiusure prolungate | 30 s | **Caso limite**: EAR dietro le lenti |

## Protocollo per persona

### Sessione `s1` (circa 8,5 minuti)

`python -m src.record_guided --participant p0X --session s1 --source http://172.20.10.1:4747/video`

| Fase | Sequenza | Durata |
| --- | --- | --- |
| Calibrazione | guarda lo schermo, occhi aperti, nessun tasto | 10 s |
| Giro A | C01 → C02 → C03 → C04 → C05 → C06 → C09 → C07 → C08 | circa 4 min |
| Giro B | C04 → C06 → C03 → C05 → C02 → C01 → C09 → C08 → C07 | circa 4 min |
| Fine | `q` salva | — |

Perché quest'ordine:
- Nei due giri l'ordine delle classi è diverso (attento → distratto → affaticato e poi distratto → attento → affaticato), come chiede il protocollo.
- Il blocco "affaticato" inizia sempre con gli sbadigli (C09) ed è sempre seguito da "distratto". Le regole contano gli sbadigli negli ultimi 2 minuti (60 s da T38) e il PERCLOS nell'ultimo minuto. Se dopo la fatica venisse subito "attento", l'eredità di questi segnali lo farebbe sembrare affaticato per un minuto o due. Dopo, invece, c'è "distratto", che nelle regole ha la precedenza, e quando arriva "attento" i segnali di fatica sono già usciti dalle finestre. Questo ritardo è un limite reale del sistema e va scritto nel README: l'eval set non lo misura.

### Sessione `s2`, luce scarsa (circa 1,5 minuti)

`python -m src.record_guided --participant p0X --session s2 --source http://172.20.10.1:4747/video`

Calibrazione di 10 s con la luce normale; nella prima pausa si spegne la luce; poi C10 → C11. La finestra si chiude da sola.

**In aula (G1) non si può spegnere la luce**: `s2` non è stata registrata. C10 e C11 restano fuori dall'eval set e il comportamento con poca luce **non è misurato**: va scritto tra i limiti nel README. Un primo tentativo interrotto dopo 28 s è in `data/recordings_scartate/`.
La calibrazione con la luce normale simula la luce che cala durante una sessione vera.
**T33 (11/12): `s2` non si registra.** Decisione del gruppo: in aula non si riesce a spegnere la luce e la demo si farà comunque con la luce accesa. Il limite resta scritto nel README.

### Sessione `s3`, occhiali (circa 1,5 minuti)

`python -m src.record_guided --participant p0X --session s3 --source http://172.20.10.1:4747/video`

Calibrazione di 10 s **con gli occhiali già indossati** (come farebbe chi li porta sempre), poi C12 → C13. La finestra si chiude da sola.
La registra chi porta occhiali da vista. **Registrata in T33 (11/12) da p04** con i propri occhiali da vista, che di solito non porta: è l'unico confronto con e senza occhiali sulla stessa persona (`p04_s1` senza, `p04_s3` con). In G1 non era stata registrata: p01 e p03 portano sempre gli occhiali e li avevano già in `s1`, quindi metà del numero principale è misurata su persone con occhiali, mentre p02 e p04 non li portano. Fino a T33 il confronto con e senza occhiali sulla stessa persona (C12, C13) non era misurato. Se nel gruppo non li porta nessuno, si usano occhiali da vista o da lettura prestati. Se non ce ne sono, C12 e C13 si segnano "non registrati" e il limite va scritto nel README. Gli occhiali da sole sono fuori ambito (vedi il canvas).

### Controlli subito dopo ogni registrazione (T12)

- Frame per etichetta: tutte e 3 le classi presenti, con durate vicine a quelle della tabella.
- `face_present` vicino al 100% in tutti i casi tranne C05.
- Intervallo tra i timestamp: la mediana è circa 1/fps, e non ci sono buchi oltre 1 s se non in C05.
- Il numero di tratti etichettati è quello atteso: 18 in `s1`, 2 in `s2` e in `s3`. Se non torna, la sessione si rifà intera, prima del checkpoint 3, e si scrive nel registro.

## Come si valuta

- **Finestre** (`src/dataset.py`): 3 s con passo 0,5 s, calcolate separatamente per ogni file dopo averlo ricampionato a 15 fps sui suoi timestamp. L'etichetta di una finestra è la classe maggioritaria. Contano come `-1` anche i frame a meno di 1 s da un cambio di etichetta (ritardo del tasto dell'operatore) e i buchi della camera oltre 0,5 s. Sono escluse le finestre con più del 20% di frame `-1` (calibrazione, pause di 2 s tra un caso e l'altro, margini).
- **Sistemi a confronto** (stessa funzione che la demo chiama in live):
  1. **classe più frequente**, cioè la classe più frequente tra le finestre dell'eval set: è il limite inferiore;
  2. **regole a soglie** con isteresi: lo stato stabile all'ultimo frame della finestra. I segnali temporali si ricalcolano facendo girare `TemporalState` e `RuleClassifier` sul file dall'inizio, con la config corrente, come in live;
  3. **regole + 1D-CNN**: "distratto" viene dalle regole, altrimenti attento o affaticato dal modello.
- **Numero principale**: **F1 macro sulle 3 classi**, sulle finestre della sessione `s1`, calcolata **per persona** e poi mediata sulle 4 persone. Accanto: accuracy e matrice di confusione (tutte le persone insieme).
- **Per caso**: la percentuale di finestre corrette per ciascun caso C01–C09, per capire *dove* sbaglia e scegliere il caso di errore da spiegare.
- **Casi limite** (`s2`, `s3`): la percentuale di finestre corrette per C10–C13 si riporta **a parte** e non entra nel numero principale.
- Si confrontano solo numeri calcolati sulle stesse finestre.

## Regole di congelamento

- Dopo il checkpoint 3 non cambiano: i file in `data/recordings/`, questo protocollo, i casi, la metrica, le regole di esclusione delle finestre.
- Durante la settimana si può migliorare il sistema e rimisurarlo **sullo stesso eval set**. Ogni modifica va nel registro con il numero prima e dopo.
- Le soglie non si tarano guardando i risultati per finestra dell'eval set. Si tarano dal vivo (T05, T06) o su RLDD.

## Dev set (T24): per tarare durante la settimana

I risultati per finestra dell'eval set li abbiamo già visti al checkpoint 3: tarare su quei file gonfierebbe il numero finale. Per questo registriamo un **dev set** con lo stesso protocollo `s1`, ma **in un altro luogo**.

- **Registrare:** `python -m src.record_guided --dev --participant p01 --session s1 --source http://IP:4747/video` salva in `data/dev/` (fuori da git, solo feature, mai video).
- **Misurare:** `python -m src.evaluate --dev` stampa il report a schermo e non scrive `risultati.md`.
- **Regola:** soglie, combinazione regole + modello e soglia del modello si scelgono sul dev set (o su RLDD); il dev set si può usare anche per addestrare. L'eval set si rilancia solo per il numero prima/dopo di ogni modifica, che va in `registro.md` ("Cambiato dopo oggi").
- Stesse persone dell'eval set e stesse abitudini con gli occhiali (p01 e p03 con, p02 e p04 senza): così il dev set non aggiunge volti nuovi; il limite dei 4 volti resta.

| File | Persona | Luogo | Data | Occhiali | Esito |
| --- | --- | --- | --- | --- | --- |
| `p01_s1` | p01 | `aula_2` (non l'aula dell'eval set) | 2026-12-11 | sì | 18/18 tratti, 507 s a 30 fps, nessun avviso, 696 finestre |
| `p02_s1` | p02 | `aula_2` (non l'aula dell'eval set) | 2026-12-11 | no | 18/18 tratti, 507 s a 30 fps, nessun avviso, 696 finestre |
| `p03_s1` | p03 | `aula_2` (non l'aula dell'eval set) | 2026-12-11 | sì | 18/18 tratti, 507 s a 30 fps, nessun avviso, 696 finestre |
| `p04_s1` | p04 | `aula_2` (non l'aula dell'eval set) | 2026-12-11 | no | 18/18 tratti, 507 s a 30 fps, nessun avviso, 696 finestre |

## Limiti dell'eval set (da riportare nel README)

- La fatica è **recitata**: diversa da quella reale di RLDD.
- Solo **4 volti**, tutti del gruppo e registrati nella stessa stanza.
- Le stesse persone hanno anche tarato le soglie dal vivo (non sui file dell'eval set): i numeri possono essere ottimisti rispetto a un estraneo.
- L'ordine dei casi evita di proposito il ritardo dei segnali di fatica (sbadigli 2 min, 60 s da T38; PERCLOS 60 s) quando si torna attenti: in uso reale quel ritardo c'è.
- Lavorare guardando la tastiera e coprirsi la bocca con la mano mentre si sbadiglia non sono tra i casi.
