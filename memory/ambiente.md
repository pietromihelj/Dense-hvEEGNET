# Ambiente condiviso sul fisso — requisiti di questo progetto

**Ultimo aggiornamento:** 2027-01-02

## Richiesta di Pietro
Sul fisso (Fedora, RTX 5080 16 GB) lavora a tre progetti che usano CUDA: dhvEEGNet (questo),
whole-brain Wilson-Cowan, un progetto su LLM. Vuole **un solo ambiente comune** e dati non
duplicati: lo spazio su disco non basta per un ambiente e una copia dei dati per ciascuno.

**Per chi compone l'ambiente:** leggere prima i requisiti di tutti e tre i progetti (qui ci sono
solo quelli di dhvEEGNet), proporre a Pietro un'unica combinazione di versioni, segnalare i
conflitti, e solo dopo installare.

## Cosa richiede dhvEEGNet
| Voce | Requisito |
|---|---|
| Python | >= 3.10 |
| GPU | NVIDIA, memoria circa 8 GB con `dtw_chunk` 2048 (512: circa 3 GB) |
| PyTorch | build CUDA >= 12.8 (richiesta dalla RTX 5080), installata a parte |
| numba-cuda | `[cu12]` con torch cu12x, `[cu13]` con torch cu13x; vincola la versione di numba, quindi di numpy |
| Librerie | numpy, scipy, scikit-learn, pandas, matplotlib, pyyaml, mne, tensorboard (`pyproject.toml`) |
| Test | pytest, eeglabio, edfio (extra `test`) |

Provato: torch 2.14.1+cu130 su T4 (Colab, Linux); CPU su Windows con Python 3.13.
**Mai provato:** RTX 5080, Fedora, conda, cu128 + numba-cuda cu12.

## Come si installa in un ambiente comune
Sul fisso Pietro usa **conda**: va bene. L'ambiente conda sta fuori dai repository e sostituisce il
`.venv` del README. Dentro l'ambiente, torch, numba-cuda e il progetto si installano con `pip`
(non mescolare con il pytorch di conda).
```bash
conda create -n ml python=3.12
conda activate ml
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -e "/percorso/Dense-hvEEGNET[test]" "numba-cuda[cu13]"
```
cu130 + cu13 e' la combinazione provata su Colab; richiede un driver che in `nvidia-smi` dichiari
CUDA >= 13.0. Con un driver piu' vecchio: cu128 + `numba-cuda[cu12]`, mai provata.
Python 3.12 e' una proposta: sul fisso nessuna versione e' stata provata.

Controllo dopo **ogni** modifica all'ambiente, anche fatta per un altro progetto
(dalla cartella del repository):
```bash
python -m pytest
python scripts/colab/check_softdtw_gpu.py
python scripts/colab/check_gpu_logic.py
```
Se i tre progetti richiedono versioni inconciliabili: ambienti separati (conda o `uv`). Entrambi
riusano dalla cache i pacchetti installati col proprio gestore; per quelli via pip serve `uv`.

## Dati e spazio
Dati in una cartella comune (proposta: `~/datasets/lemon`, `~/datasets/tuab`), mai dentro i
repository. Nessuna modifica al codice: i percorsi si passano al lancio
(`--set data.root=... data.cache=... experiment.dir=...`).

| Cosa | Spazio |
|---|---|
| LEMON preprocessato, 203 soggetti | 11,9 GB |
| Cache dei segmenti (61 canali x 1000 campioni float32, 244 kB l'uno) | stima: circa 4 GB giovani occhi chiusi, 12 GB LEMON completo |
| TUAB originale (cancellabile dopo `prepare`) | circa 60 GB, non letto sulla fonte ufficiale |
| TUAB processato intero, 19 canali, una sola cache | stima: circa 75 GB |
| Checkpoint ed esperimenti | non misurato |

La cache si rigenera con `prepare` e si può cancellare a training finiti.
