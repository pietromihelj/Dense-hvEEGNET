# Risultati — numeri e commento

**Ultimo aggiornamento:** 2027-01-01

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

## GPU
Mai eseguito. Da fare: `scripts/colab/check_gpu_logic.py` e `check_gpu_speed.py` su T4.
