# Risultati — numeri e commento

**Ultimo aggiornamento:** 2027-01-02

Nessun training vero. Tutto quanto segue è **verifica del codice** su dati sintetici o su un file campione: nessuna conclusione scientifica.

## Singolo batch sintetico (8 segmenti, 8 canali x 200 campioni, CPU, senza dropout)
| modello | loss | PCC |
|---|---|---|
| baseline, 300 passi | soft-DTW | 0,97 |
| compatto lineare, 300-900 passi | soft-DTW | 0,23 (beta 0 o 1) |
| compatto MLP, 300 passi | soft-DTW | 0,23 |
| compatto lineare, 600 passi | MSE | 0,99 |
| compatto lineare, 300 passi | soft-DTW + MSE | 0,99 |

## Codice
- 54 test passati sul portatile (CPU); controllo logico per Colab 8/8 in modalità CPU.
- Campione LEMON `sub-010002_EC` (cancellato dopo la prova): 250 Hz, 59 canali (mancano T7 e TP7 rispetto ai 61 dedotti), VEOG assente, annotazioni `boundary`, filtrato ~45 Hz; 118 segmenti da 4 s.
- Parametri con 61 canali: baseline 9.472, dhvEEGNet di default circa 810 mila.

## GPU (T4, Colab, 2027-01-01) — versione PyTorch della soft-DTW
- Logica: 8/8. Passo di training (batch 30, 61 x 1000): 19,4 / 10,7 / 6,1 / 4,4 s con dtw_chunk 128 / 256 / 512 / 1024 (picco fino a 5,1 GB).
- Kernel CUDA, prima esecuzione: valori e gradienti uguali alla versione PyTorch nei casi riusciti (errore <= 4e-5); 5/9 per un errore con chunk di una sola coppia (corretto; riprova 9/9).
- Sola soft-DTW, 1830 coppie x 1000 campioni: PyTorch chunk 1024 4,26 s; CUDA 512 / 1024 / 2048: 1,19 / 1,15 / 1,00 s (1,9 / 3,9 / 6,9 GB). `dtw_chunk` predefinito: 2048.
- Con kernel, 33.000 segmenti, passo a dtw_chunk 512 / 2048: baseline 1,37 / 1,15 s (3,0 / 8,0 GB), compatto 1,58 / 1,13 s (2,6 / 7,6 GB); 80 epoche circa 28-38 h.

## GPU (T4, 2027-01-02) — valutazione
- `check_softdtw_gpu.py` 15/15. Un batch 30 x 61 x 1000: DTW 0,28 s, PLV MAE 0,06 s, tutte le metriche 0,42 s.
- Test sul portatile: 65 passati.
