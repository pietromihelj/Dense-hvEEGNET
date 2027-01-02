# Volatile — sessione corrente

**Ultimo aggiornamento:** 2027-01-02

## Dove siamo
Codice completo su GitHub (`pietromihelj/Dense-hvEEGNET`, pubblico). Nessun training vero. Su T4 (2027-01-02)
`check_softdtw_gpu.py` 15/15: soft-DTW, DTW delle metriche e PLV su GPU. Numeri in `risultati.md`.

## Prossimi passi
Sul fisso, nell'ordine di `fisso.md` (ambiente: `ambiente.md`). Da fare subito: richiesta di accesso al TUAB.

## Aperto
- Confermare la lista dei 61 canali LEMON (T7, TP7 dedotti) e la politica per i canali mancanti.
- Lettore TUAB non provato su file veri; interfaccia TensorBoard non aperta.
- Correlazioni e probe solo su z1; stabilità delle mode non confrontata tra split.

## Regole di Pietro
- Portatile: solo codice e test; niente training né grandi download; a test finiti cancellare campioni e ambiente.
- Chiudere la definizione prima di implementare.
