# Volatile — sessione corrente

**Ultimo aggiornamento:** 2027-01-01

## Dove siamo
Codice completo su GitHub (`pietromihelj/Dense-hvEEGNET`, pubblico), loss soft-DTW + MSE. Nessun training vero, mai eseguito su GPU.

## Prossimi passi
1. Pietro: i due script in `scripts/colab/` su Colab (T4), poi mandare l'output.
2. Sul fisso (RTX 5080): `check_gpu_speed.py`, `lemon-channels`, `prepare`, baseline, PCA, sweep.

## Aperto
- Confermare la lista dei 61 canali LEMON (T7, TP7 dedotti) e la politica per i canali mancanti.
- Lettore TUAB non provato su file veri; interfaccia TensorBoard non aperta.
- Correlazioni e probe solo su z1; stabilità delle mode non confrontata tra split.

## Regole di Pietro
- Portatile: solo codice e test; niente training né grandi download; a test finiti cancellare campioni e ambiente.
- Chiudere la definizione prima di implementare.
