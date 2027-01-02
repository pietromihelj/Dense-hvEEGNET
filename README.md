# Dense-hvEEGNET

dhvEEGNet (*Dense Hierarchical Variational EEGNet*): can the very large latent maps of hvEEGNet
be replaced by compact, hierarchical, conditioned bottlenecks while keeping the reconstruction?

Progetto per il corso di Computational Neuroscience.

**Stato:** il codice gira e supera i test funzionali su dati sintetici. Non è ancora stato eseguito
alcun training vero, e nulla è stato provato su GPU.

## Architettura

```
h3 = TE(x)   h2 = SP(h3)   h1 = SC(h2)
z1 ~ E1(h1)        z2 ~ E2(h2, z1)        z3 ~ E3(h3, z1, z2)
x̂ = DecTE(Φ3(DecSP(Φ2(DecSC(D1(z1)), D2(z2))), D3(z3)))
p(z1) = N(0,I) o GMM    p(z2|z1) da DecSC    p(z3|z1,z2) da DecSP
```

| Livello | Feature (61 canali) | Compressione | Latente di default |
|---|---|---|---|
| z1 | 16×1×100 | vettore (appiattito) | 64 |
| z2 | 16×1×1000 | matrice: righe e tempo | 8×16 |
| z3 | 8×61×1000 | matrice: (filtri×canali) e tempo | 16×32 |

Il layout è scelto per livello in `model.latents` (`layout: flat` o `matrix`).
Le differenze rispetto al paper sono in [docs/differences.md](docs/differences.md).

## Installazione

Portatile (Windows, solo sviluppo):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\pip install torch
.venv\Scripts\pip install -e ".[test]"
.venv\Scripts\python -m pytest
```

Fisso (Fedora, RTX 5080). La RTX 5080 richiede una build di PyTorch con CUDA 12.8 o successiva
(controlla il comando aggiornato su pytorch.org):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[test]"
pip install "numba-cuda[cu12]"        # kernel soft-DTW: cu12 con torch cu128, cu13 con torch cu13x
python -m pytest
python scripts/colab/check_softdtw_gpu.py
python scripts/colab/check_gpu_logic.py
python scripts/colab/check_gpu_speed.py
```

Il training usa `training.device: cuda` e si ferma con un errore se la GPU non c'è.

## Prova su Colab (solo logica GPU)

Su un runtime GPU:

```
!git clone https://github.com/pietromihelj/Dense-hvEEGNET.git
%cd Dense-hvEEGNET
!pip install -q "numba-cuda[cu13]"
!python scripts/colab/check_softdtw_gpu.py
!python scripts/colab/check_gpu_logic.py
!python scripts/colab/check_gpu_speed.py --segments 33000
```

La soft-DTW su GPU usa kernel numba-cuda (`loss.dtw_backend: auto`). Se il pacchetto manca si ripiega
sulla versione PyTorch, molto più lenta, con un avviso; `cuda` dà invece errore, `torch` la forza.

Se il repository diventa privato: `python scripts/make_colab_zip.py` crea uno zip del codice da caricare.

## Prova completa su dati sintetici (CPU, pochi minuti)

```bash
python -m dhveegnet sweep configs/sweep_synthetic.yaml
```

## Esperimenti su LEMON (fisso)

```bash
RAW=/percorso/EEG_Preprocessed
META=/percorso/META_File_IDs_Age_Gender_Education_Drug_Smoke_SKID_LEMON.csv

# 0. Quanti soggetti hanno canali mancanti? Decidi data.missing_channels in base a questo.
python -m dhveegnet lemon-channels $RAW

# 1. Segmenti, controllo qualità, split per soggetto
python -m dhveegnet prepare --config configs/lemon.yaml --set data.root=$RAW data.metadata=$META
```

### Esperimenti a stadi

Una scala: ogni gradino si lancia a mano, dopo aver guardato il precedente. Tutti scrivono in
`experiments/sweep_lemon`, quindi baseline, PCA e run già finite vengono riusate.

```bash
D="--set data.root=$RAW data.metadata=$META"

# 1. Baseline hvEEGNet e scree plot (1 training).
python -m dhveegnet sweep configs/stages/1_baseline.yaml $D

# 2. PCA sulle feature della baseline, senza riaddestrare: serve solo a trovare l'intorno delle taglie.
python -m dhveegnet suggest-sweep --scree experiments/sweep_lemon/pca/scree.json \
    --template configs/stages/2_pca_posthoc.yaml --out configs/stages/2_points.yaml
python -m dhveegnet sweep configs/stages/2_points.yaml $D

# 3. Lineare: più taglie, una per lancio, dalla piccola plausibile fino alla minima che passa.
python -m dhveegnet sweep configs/stages/3_linear.yaml $D

# 4. MLP: parte sotto la taglia trovata e la raffina. 5. GMM: solo se lineare e MLP non passano.
python -m dhveegnet sweep configs/stages/4_mlp.yaml $D
python -m dhveegnet sweep configs/stages/5_gmm.yaml $D
```

**Criterio per passare**, sulla validazione: DTW normalizzata entro il 5% dalla baseline
(`dtw_vs_baseline` nel report) e ricostruzioni che reggono a occhio (`examples_*.png`).

Se nemmeno la taglia grande passa, prima del GMM conviene la stessa taglia con `--set loss.beta=0`:
distingue un problema di prior da uno di ottimizzazione. Il GMM è il prior di z1, non aggiunge capacità.

**Test:** si usa una sola volta, a scelte fatte, per i numeri del report:

```bash
python -m dhveegnet evaluate --checkpoint experiments/sweep_lemon/baseline/best.pt --split test
python -m dhveegnet evaluate --checkpoint experiments/sweep_lemon/<run scelta>/best.pt --split test
```

Alla fine le taglie restanti, per completare la curva. La griglia completa resta in
`configs/sweep_lemon.yaml`.

Singolo modello, singola valutazione, report:

```bash
python -m dhveegnet train --config configs/lemon.yaml --set model.type=dhveegnet experiment.name=prova
python -m dhveegnet evaluate --checkpoint experiments/prova/best.pt
python -m dhveegnet report --experiments experiments --out reports
```

Rilanciando `train` con lo stesso nome si riprende da `last.pt`.

## Monitor

```bash
tensorboard --logdir experiments
```

Mostra loss, DTW, KL per livello, norma del gradiente, memoria GPU, tempo per epoca e ricostruzioni.
Ogni run ha anche `status.json` (stato e tempo residuo) e `metrics.csv`; ogni sweep ha
`sweep_status.csv`.

La guida completa per il fisso è in `memory/fisso.md`.

## TUAB e classi separate

`configs/tuab.yaml` (19 canali, notch 60 Hz). Solo modello compatto, un file per insieme di dati:

```bash
# Una sola volta: tutto il TUAB in cache/tuab (le classi si filtrano leggendo la cache).
python -m dhveegnet prepare --config configs/tuab.yaml --set data.root=data/tuab
for n in misto normali anormali; do
  python -m dhveegnet train --config configs/tuab.yaml configs/tuab/$n.yaml
done
python -m dhveegnet evaluate --checkpoint experiments/tuab/misto/best.pt --split val
```

Il GMM si aggiunge con
`--set model.prior=gmm model.gmm_components=4 experiment.name=misto_gmm4`. Ogni epoca usa
12.000 segmenti estratti di nuovo a caso (`training.max_train_batches`), validazione e valutazione un
sottoinsieme sparso su tutto lo split: il tempo non dipende dalla dimensione del dataset. Dopo `prepare`
gli originali si possono cancellare.

Il modello da usare è quello che ha vinto su LEMON (metodo, taglia e prior): copiarlo nei tre file di
`configs/tuab/`. Il GMM si aggiunge altrimenti solo se dai latenti non si capisce nulla.

- Senza baseline il compatto parte **da zero**, non dal tronco di un hvEEGNet: non è mai stato provato
  su dati veri. Se non impara, serve la baseline TUAB per inizializzarlo.
- Il lettore TUAB segue il formato documentato: **non è stato provato su file veri**.
- Seizure: è un altro corpus (TUSZ) con annotazioni proprie; il lettore è da scrivere.

## Cose da sapere prima del primo training

- **Canali LEMON.** Il file campione ha 59 canali. La lista dei 61 aggiunge T7 e TP7 per deduzione:
  verificala con `lemon-channels`. Con il default `drop_recording` un soggetto a cui manca un canale
  viene scartato.
- **Filtro.** Il campione è a 250 Hz e già filtrato intorno a 45 Hz: la banda 0.5–100 Hz non
  recupera le frequenze rimosse.
- **Loss.** `loss.dtw_weight × soft-DTW + loss.mse_weight × errore quadratico`, entrambi sommati su
  tempo e canali (default 1 e 1, stessi per baseline e compatto). Loss del paper:
  `--set loss.mse_weight=0`.
- **soft-DTW da sola e modelli compatti.** Su un singolo batch sintetico, partendo da zero, il modello base
  impara la forma d'onda (PCC 0.97); quello compatto lineare/MLP abbassa molto la soft-DTW ma resta a
  PCC ≈ 0.23, con o senza KL. Con loss MSE lo stesso modello arriva a 0.99, quindi l'architettura
  passa i gradienti. Nello sweep ogni modello compatto parte dal tronco del baseline; controlla
  comunque PCC e ricostruzioni, non solo la loss. È un'osservazione su dati giocattolo.
- **Memoria soft-DTW:** circa `loss.dtw_chunk × 1000² × 4` byte (2048, predefinito: un batch da 30 × 61 canali sta in un blocco, picco totale circa 8 GB; se la memoria non basta, 512 → circa 3 GB).
- Non interpretare le componenti GMM come classi senza guardare purezza e NMI nel report.

## Struttura

```
configs/   src/dhveegnet/{data,models,losses,metrics,training,evaluation,interpretation}
scripts/   tests/   docs/   experiments/ e reports/ (non versionati)
```
