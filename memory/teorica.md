# Memoria teorica

**Ultimo aggiornamento:** 2027-01-02

> Sapere stabile: fondamenta + storico dei ragionamenti, risultati e loro significato,
> il *perché* delle direzioni prese. Cresce nel tempo, senza doppioni.
> Il brief completo è nel file `brief-claude-code-hveegnet-cisotto-v2.md` (radice, non versionato).

## Fondamenta (immutabile)
- **Genesi:** progetto del corso di Computational Neuroscience su hvEEGNet (HVAE su EEGNet, loss DTW). Separato dal progetto whole-brain WC/JR: non mescolare.
- **Obiettivo:** sostituire gli enormi latenti di hvEEGNet con colli di bottiglia compatti, gerarchici e condizionati, mantenendo quasi invariata la ricostruzione e rendendo i latenti più densi e interpretabili.
- **Criterio:** errore entro circa 1-5% sopra il baseline con la dimensionalità minima; risultato negativo accettabile se documentato con curva capacità-ricostruzione.
- **Vincoli:** niente skip che aggirino il bottleneck; latenti sempre condizionati; split per soggetto; non interpretare le componenti GMM come classi senza verifica; i dati li scarica Pietro.
- **Stato di partenza (2027-01-01):** solo il brief.

## Decisioni di impianto
- **Baseline** = codice degli autori (ramo `hvEEGNet_paper`), che prevale sul testo del paper dove non coincidono. Senza licenza: riscritto da zero. Differenze in `docs/differences.md`.
- **dhvEEGNet** = schema di Pietro, non il condizionamento degli autori: `E2(h2, z1)`, `E3(h3, z1, z2)` ricevono direttamente gli z; `DecSC(D1(z1))`; prior `p(z2|z1)` da DecSC, `p(z3|z1,z2)` da DecSP; GMM solo su z1. Il confronto con il baseline cambia quindi due cose (dimensione e condizionamento).
- **Notazione:** h1 = uscita separabile (la più profonda), h2 = spaziale, h3 = temporale.
- **Forma dei latenti:** z1 appiattito (h1 mescola già tutto); z2 e z3 a matrice (righe e tempo compressi separatamente): h3 appiattito costerebbe decine di milioni di parametri, per PCA, lineare e MLP allo stesso modo. Se z2 viene piccolo, provare h2 appiattito (`model.latents.z2.layout: flat`). h2 ha solo 16 righe.
- **Confronto alla pari:** PCA e lineare sono gli stessi moduli affini; ordine PCA -> lineare -> MLP.
- **Filtro:** 0,5-100 Hz e notch sempre; sul preprocessato LEMON (già tagliato ~45 Hz) non recupera nulla.
- **Scarti:** si buttano i segmenti difettosi. Canale mancante per un intero soggetto: decidere dopo il conteggio (`lemon-channels`).

## Storico ragionamenti e risultati
### 2027-01-02 Scala rivista (aggiorna quella qui sotto)
- Deciso da Pietro: il lineare ha più taglie (è lì che si trova la dimensione); l'MLP raffina e ne richiede meno; il GMM, su LEMON e su TUAB, solo se gli altri due non passano (sul TUAB anche se i latenti non si capiscono). Comandi e numeri di training in `fisso.md`.
### 2027-01-02 Metriche
- Decisione di Pietro: Phase MAE tolta (lenta, ridondante fra molte altre); resta la PLV MAE per banda. Su GPU solo le metriche costose (DTW, PLV): le altre costano centesimi di secondo.
### 2027-01-02 La scala degli esperimenti (sostituisce gli stadi del 2027-01-01)
- Deciso da Pietro: baseline; PCA post-hoc solo per trovare l'intorno delle taglie (niente PCA riaddestrate, scostamento dal brief); lineare dalla taglia piccola, si sale fino al minimo che funziona; MLP e GMM da lì, si scende.
- Passa: DTW normalizzata su validazione entro il 5% dalla baseline + controllo visivo. Il test si usa una volta, a fine scelte.
- Dati (deciso il 2027-01-02, il vincolo è il tempo di training): LEMON solo giovani EC; TUAB intero in una cache, 12.000 segmenti a caso per epoca (il costo dipende dai passi, non dalla dimensione del dataset). Sul TUAB va il modello che vince su LEMON. La trasferibilità si giudica da loss e metriche su TUAB.
- TUAB: solo compatto (misto, normali, anormali); baseline TUAB solo se le metriche insospettiscono. È ricerca aperta, senza obiettivo di funzionamento; poi magari seizure (TUSZ, lettore da scrivere). Nel TUH non c'è un corpus sleep.

### 2027-01-01 Esperimenti a stadi
- Deciso da Pietro: stadi, perché a seconda dei risultati alcune prove si fanno e altre no. 1 baseline+scree, 2 PCA post-hoc, 3 lineare+MLP su 4 taglie, 4 PCA fissa e GMM al ginocchio (13 training invece di 33; circa 16 giorni di GPU con LEMON completo e TUAB, stima da T4).
- Scostamento dal brief: la PCA riaddestrata viene dopo lineare e MLP.

### 2027-01-01 Soft-DTW con kernel numba-cuda
- Su T4 la versione PyTorch era il collo di bottiglia (ciclo Python sulle anti-diagonali ripetuto per ogni chunk). Pietro ha chiesto la versione su GPU.
- Un lancio per anti-diagonale, griglia (coppie, celle); matrice R (T, T, coppie) float32. La versione PyTorch resta come riferimento e ripiego (`loss.dtw_backend`). [superato 2027-01-02: anche la DTW delle metriche ha il suo kernel]
- numba-cuda è in sola manutenzione secondo la sua documentazione: se smettesse di funzionare, l'alternativa è riscrivere i due kernel.

### 2027-01-01 Prima stesura del codice
- Latenti originali (61 canali): z1 1.600, z2 16.000, z3 488.000 = 505.600, contro 61.000 valori in ingresso. Default compatto: 704.
- soft-DTW riscritta in PyTorch (stessa definizione del CUDA degli autori: gamma 1, distanza quadratica, somma sui canali); gradiente uguale a un riferimento ingenuo.
- Osservazione con sola soft-DTW su un batch sintetico (numeri in `risultati.md`): il compatto abbassa molto la loss senza seguire la forma d'onda. La soft-DTW permette di deformare il tempo, quindi una loss bassa non implica campioni allineati; con MSE lo stesso modello segue il segnale. La causa (paesaggio di ottimizzazione partendo da zero) è un'interpretazione, non dimostrata, e su dati giocattolo.

### 2027-01-01 Loss: soft-DTW + errore quadratico
- Decisione di Pietro: aggiungere l'MSE (funzionava nella sua tesi). `loss = dtw_weight*softDTW + mse_weight*SSE`, default 1 e 1, uguali per baseline e compatto; SSE sommata sul tempo per avere la stessa scala della soft-DTW.
- La loss del paper (e del brief, "DTW da subito") si ottiene con `mse_weight: 0`: da dichiarare nel report quale si è usata.
- Sul batch sintetico la loss combinata risolve lo stallo del compatto.
