# Guida per il fisso (Fedora, RTX 5080)

**Ultimo aggiornamento:** 2027-01-02

Tutto quello che serve per lavorare sul fisso partendo dal solo clone. Ambiente conda e spazio:
`ambiente.md`. Il briefing completo **non è nel repository** (resta sul portatile): qui ci sono le
decisioni operative che lo superano.

## 0. Preparazione (una volta)
Installazione: `ambiente.md`. Poi, dalla cartella del repository:
```bash
python -m pytest
python scripts/colab/check_softdtw_gpu.py     # atteso 15/15
python scripts/colab/check_gpu_logic.py
python scripts/colab/check_gpu_speed.py --segments 12000     # tempi veri: rifare le stime
```

## 1. LEMON (solo giovani a occhi chiusi)
Download: bastano i file EC (circa 6 GB, tutte le età; il filtro «young» è in `configs/lemon.yaml`).
```bash
B=https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON
wget -c -r -np -nd -A "*_EC.set,*_EC.fdt" -P ~/datasets/lemon $B/EEG_MPILMBB_LEMON/EEG_Preprocessed_BIDS_ID/EEG_Preprocessed/
wget -P ~/datasets/lemon $B/Behavioural_Data_MPILMBB_LEMON/META_File_IDs_Age_Gender_Education_Drug_Smoke_SKID_LEMON.csv
RAW=$HOME/datasets/lemon
META=$RAW/META_File_IDs_Age_Gender_Education_Drug_Smoke_SKID_LEMON.csv
D="--set data.root=$RAW data.metadata=$META data.cache=$HOME/datasets/cache/lemon"
python -m dhveegnet lemon-channels $RAW       # PRIMA di lanciare: vedi sotto
```
**Canali:** la lista dei 61 in `data/lemon.py` aggiunge T7 e TP7 per deduzione, e con
`drop_recording` un soggetto a cui ne manca uno viene scartato. Decidere
`data.missing_channels` guardando l'output.

Attesi 138 giovani con EEG preprocessato, circa 4 GB di cache.

Esiste sul fisso anche una copia **raw** di LEMON (NEMAR nm000179, BrainVision, 2500 Hz, 143
giovani, 92 GB) di un altro progetto. Usarla richiede un lettore nuovo (BrainVision, blocchi EC
dai marker, metadati) che **non è scritto**.

## 2. Scala degli esperimenti su LEMON
Domanda: si può comprimere lo spazio latente senza perdere ricostruzione?
**Passa:** DTW normalizzata su validazione entro il 5% dalla baseline (`dtw_vs_baseline`) e
ricostruzioni che reggono a occhio.

| Passo | Cosa | Training (tipico) |
|---|---|---|
| 1 | baseline hvEEGNet + scree plot | 1 |
| 2 | PCA post-hoc, per l'intorno delle taglie | 0 |
| 3 | compatto lineare: **più taglie**, una per lancio, finché si trova la minima che passa | 4 (da 2 a 5) |
| 4 | compatto MLP: parte sotto la taglia trovata dal lineare e la raffina | 2 (da 1 a 2) |
| 5 | GMM, **solo se lineare e MLP non passano** | 0 (4 se serve) |
| 6 | test, una sola volta, a scelte fatte | 0 |

```bash
python -m dhveegnet sweep configs/stages/1_baseline.yaml $D
python -m dhveegnet suggest-sweep --scree experiments/sweep_lemon/pca/scree.json \
    --template configs/stages/2_pca_posthoc.yaml --out configs/stages/2_points.yaml
python -m dhveegnet sweep configs/stages/2_points.yaml $D
python -m dhveegnet sweep configs/stages/3_linear.yaml $D    # nuova taglia = nuovo nome (a, b, c...)
python -m dhveegnet sweep configs/stages/4_mlp.yaml $D
python -m dhveegnet sweep configs/stages/5_gmm.yaml $D       # solo se serve
python -m dhveegnet evaluate --checkpoint experiments/sweep_lemon/<run scelta>/best.pt --split test
python -m dhveegnet evaluate --checkpoint experiments/sweep_lemon/baseline/best.pt --split test
```
Se nemmeno la taglia grande passa: prima del GMM, la stessa taglia con `loss.beta=0` (aggiunto
dentro lo stesso `--set` di `$D`), per distinguere un problema di prior da uno di ottimizzazione.

## 3. TUAB (dopo LEMON)
Accesso: modulo su https://isip.piconepress.com/projects/nedc/html/tuh_eeg/ (**da inviare
presto**), poi `tuh_eeg_abnormal/v3.0.1` con le istruzioni ricevute (circa 60 GB).

Nei tre file `configs/tuab/` copiare **metodo, taglia e prior che hanno vinto su LEMON**.
```bash
C="$HOME/datasets/cache/tuab"
python -m dhveegnet prepare --config configs/tuab.yaml --set data.root=$HOME/datasets/tuab data.cache=$C
for n in misto normali anormali; do
  python -m dhveegnet train --config configs/tuab.yaml configs/tuab/$n.yaml --set data.cache=$C
done
```
Una sola cache (circa 75 GB, stima); dopo `prepare` gli originali si possono cancellare.
12.000 segmenti per epoca estratti di nuovo a caso, 80 epoche. Il GMM (2, 4, 8 componenti) solo se
il compatto non passa o dai latenti non si capisce nulla:
`--set data.cache=$C model.prior=gmm model.gmm_components=4 experiment.name=misto_gmm4`
(un solo `--set`: un secondo sostituisce il primo).

Dopo: crisi (corpus TUSZ, lettore **da scrivere**, mentre si addestra la prima parte).

## 4. Controllo e report
```bash
tensorboard --logdir experiments
python -m dhveegnet report --experiments experiments --out reports
```
Un training interrotto riprende da `last.pt` rilanciando lo stesso comando.

## Tempi stimati sulla 5080 (mai misurati: circa 3 volte la T4)
Circa 4 h a training. LEMON tipico 7 training, circa 27 h; TUAB 3 training, circa 11 h; totale
circa 39 h. Con il GMM su LEMON: circa +15 h.

## Mai provato
RTX 5080, Fedora, conda; lettore TUAB su file veri; training vero di qualunque modello;
interfaccia TensorBoard. Il compatto sul TUAB parte da zero (senza baseline): se non impara, serve
la baseline TUAB per inizializzarlo.

## Nota sul briefing
Il briefing chiede il confronto tra prior gaussiano e GMM. Saltando il GMM quando il compatto
passa, quel confronto non si fa: dichiararlo nel report.
