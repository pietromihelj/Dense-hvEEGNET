# Differences from the paper and the original code

Reference: Cisotto et al., Front. Neuroinform. 2024 (doi 10.3389/fninf.2024.1459970) and
github.com/jesus-333/Variational-Autoencoder-for-EEG-analysis, branch `hvEEGNet_paper`.
That repository has no licence file, so this is an independent reimplementation.

## Baseline (`model.type: hveegnet`)
Layers, hierarchy, combination by 1x1 convolution, posterior-as-correction-of-prior, KL (summed over
dimensions, beta=1), AdamW(lr 0.01, wd 0.01), exponential decay 0.999, batch 30, 80 epochs follow
the authors' code. Where the text of the paper and the code disagree, the code is followed.

| Point | Original | Here |
|---|---|---|
| soft-DTW | CUDA kernel with numba | same definition in PyTorch (gamma 1, squared distance, channel sum) |
| Reconstruction loss | soft-DTW only | soft-DTW + squared error (`loss.mse_weight`, 0 = paper) |
| Last time sample | dropped by a slicing bug | included |
| Skip of the posterior correction | skipped when the feature sums to zero | always applied |
| Reported DTW | normalised by path length | same (`metrics/reconstruction.py`) |
| Data | BCI IV 2a, 22 channels | any channel count |

## Compact model (`model.type: dhveegnet`)
Project scheme, not the authors':
- E2 receives z1 directly and E3 receives z1 and z2; the posterior is not a correction of the prior.
- DecSC takes D1(z1) directly (no combination with a zero tensor).
- Latents are vectors or small matrices. Posterior log-variance comes from a second linear map.
- PCA and learned-linear are the same affine modules, so they compare like for like. The matrix
  layout compresses rows and time separately (2D-PCA), which is more restrictive than a full PCA of
  the flattened feature.
- The decoder blocks and Phi2/Phi3 can be initialised from a trained baseline (`model.init_from`).

Comparing baseline and compact model therefore changes two things: latent size and how the encoders
are conditioned.

## Metriche di fase

Solo PLV MAE, per banda (guadagno di un Butterworth 4 a fase zero e trasformata di Hilbert nel dominio della frequenza, in PyTorch). La Phase MAE del brief e' stata tolta (decisione di Pietro, 2027-01-02): lenta da calcolare e ridondante fra le molte altre metriche.
