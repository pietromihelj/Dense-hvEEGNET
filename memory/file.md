# Memoria applicativa

**Ultimo aggiornamento:** 2027-01-02

## Struttura
Pacchetto `src/dhveegnet/`, CLI `python -m dhveegnet <comando>` (`__main__.py`):
prepare, train, pca, evaluate, sweep, suggest-sweep, report, lemon-channels.

| file | cosa fa |
|---|---|
| `config.py` | `DEFAULTS` + YAML + `--set`; chiavi sconosciute rifiutate |
| `utils.py` | device (cuda senza fallback), seed, versione codice, json |
| `data/recording.py` | `Recording` (uV), lettori EEGLAB/EDF |
| `data/{lemon,tuab,synthetic}.py` | indice e metadati per dataset |
| `data/blocks.py` | canali mancanti, filtro, resample, segmenti (mai oltre un `boundary`), QC |
| `data/prepare.py`, `split.py`, `dataset.py` | cache `segments.f32/.csv` + `info.json`, split per soggetto, scaling dal train |
| `models/eegnet.py` | blocchi TE/SP/SC e decoder, `feature_shapes` |
| `models/hveegnet.py` | baseline (codice degli autori) |
| `models/dhveegnet.py` | schema compatto; `compress.py` PCA/lineare/MLP flat o matrix; `priors.py` GMM |
| `models/build.py` | costruzione, trasferimento dal baseline, checkpoint |
| `losses/softdtw.py`, `vae.py` | soft-DTW/DTW con gradiente proprio (backend CUDA o PyTorch); loss combinata + KL |
| `losses/softdtw_cells.py`, `softdtw_cuda.py` | cella della ricorsione (testata su CPU) e kernel numba-cuda |
| `metrics/` | ricostruzione e latenti |
| `training/trainer.py`, `orchestrator.py` | training/resume/TensorBoard; sweep da YAML |
| `interpretation/pca.py` | PCA streaming di h1,h2,h3 |
| `evaluation/evaluate.py`, `report.py` | metriche, PCA post-hoc, figure e `report.md` |

Fuori dal pacchetto: `configs/` (synthetic, lemon, tuab, sweep_*, `stages/`, `tuab/`; TUAB: una cache, classi filtrate da `Segments`), `scripts/colab/`, `tests/`, `docs/differences.md`.

Guida operativa per il fisso: `memory/fisso.md`; ambiente condiviso: `memory/ambiente.md`.

## Convenzioni
- Nessuna dimensione fissa su canali o tempo: tutto da `feature_shapes`.
- Chiave nuova di configurazione: va in `DEFAULTS` e in `validate`.
- Codice in inglese; README e memoria in italiano.
- Ogni codice GPU riceve `device`; test su CPU.
