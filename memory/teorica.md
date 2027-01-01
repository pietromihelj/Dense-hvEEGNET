# Memoria teorica

**Ultimo aggiornamento:** 2027-01-01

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
### 2027-01-01 Prima stesura del codice
- Latenti originali (61 canali): z1 1.600, z2 16.000, z3 488.000 = 505.600, contro 61.000 valori in ingresso. Default compatto: 704.
- soft-DTW riscritta in PyTorch (stessa definizione del CUDA degli autori: gamma 1, distanza quadratica, somma sui canali); gradiente uguale a un riferimento ingenuo.
- Osservazione con sola soft-DTW su un batch sintetico (numeri in `risultati.md`): il compatto abbassa molto la loss senza seguire la forma d'onda. La soft-DTW permette di deformare il tempo, quindi una loss bassa non implica campioni allineati; con MSE lo stesso modello segue il segnale. La causa (paesaggio di ottimizzazione partendo da zero) è un'interpretazione, non dimostrata, e su dati giocattolo.

### 2027-01-01 Loss: soft-DTW + errore quadratico
- Decisione di Pietro: aggiungere l'MSE (funzionava nella sua tesi). `loss = dtw_weight*softDTW + mse_weight*SSE`, default 1 e 1, uguali per baseline e compatto; SSE sommata sul tempo per avere la stessa scala della soft-DTW.
- La loss del paper (e del brief, "DTW da subito") si ottiene con `mse_weight: 0`: da dichiarare nel report quale si è usata.
- Sul batch sintetico la loss combinata risolve lo stallo del compatto.
