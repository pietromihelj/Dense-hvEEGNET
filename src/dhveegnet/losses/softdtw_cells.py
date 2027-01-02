"""One cell of the soft-DTW recursion, of its gradient, and of classic DTW.

Plain Python on purpose: the same functions are compiled as CUDA device functions
(softdtw_cuda.py) and run as they are, on CPU arrays, by the tests.

Arrays, float32, with the pair index ``b`` last so that neighbouring GPU threads
read neighbouring memory:
    x, y   (T, N)       signals
    R      (T, T, N)    accumulated soft cost
    E      (3, T, N)    alignment weights of the last three anti-diagonals (k % 3)
    grad   (T, N)       d softDTW / dx, zero on entry

Every constant is float32: one float64 operand would move the whole expression to
double precision, which is many times slower on consumer GPUs.
"""
import math

import numpy as np


def forward_cell(R, x, y, b, i, k, gamma):
    """R[i, j] = (x_i - y_j)^2 + softmin of the three predecessors, with j = k - i."""
    j = k - i
    diff = x[i, b] - y[j, b]
    if k == 0:
        R[0, 0, b] = diff * diff
        return
    up = np.float32(math.inf)
    left = np.float32(math.inf)
    diag = np.float32(math.inf)
    if i > 0:
        up = R[i - 1, j, b]
    if j > 0:
        left = R[i, j - 1, b]
    if i > 0 and j > 0:
        diag = R[i - 1, j - 1, b]
    low = min(up, left, diag)
    total = (math.exp((low - up) / gamma) + math.exp((low - left) / gamma)
             + math.exp((low - diag) / gamma))
    R[i, j, b] = diff * diff + low - gamma * math.log(total)


def share(R, b, i, j, si, sj, gamma):
    """Weight of cell (i, j) in the soft minimum taken by its successor (si, sj)."""
    up = np.float32(math.inf)
    left = np.float32(math.inf)
    diag = np.float32(math.inf)
    if si > 0:
        up = R[si - 1, sj, b]
    if sj > 0:
        left = R[si, sj - 1, b]
    if si > 0 and sj > 0:
        diag = R[si - 1, sj - 1, b]
    low = min(up, left, diag)
    total = (math.exp((low - up) / gamma) + math.exp((low - left) / gamma)
             + math.exp((low - diag) / gamma))
    return math.exp((low - R[i, j, b]) / gamma) / total


def backward_cell(R, E, grad, x, y, b, i, k, gamma):
    """E[i, j] from the successors, which lie on anti-diagonals k+1 and k+2."""
    t = x.shape[0]
    j = k - i
    weight = np.float32(0.0)
    if i == t - 1 and j == t - 1:
        weight = np.float32(1.0)
    if i + 1 < t:
        weight = weight + E[(k + 1) % 3, i + 1, b] * share(R, b, i, j, i + 1, j, gamma)
    if j + 1 < t:
        weight = weight + E[(k + 1) % 3, i, b] * share(R, b, i, j, i, j + 1, gamma)
    if i + 1 < t and j + 1 < t:
        weight = weight + E[(k + 2) % 3, i + 1, b] * share(R, b, i, j, i + 1, j + 1, gamma)
    E[k % 3, i, b] = weight
    diff = x[i, b] - y[j, b]
    # Each row i appears once on an anti-diagonal, so threads never collide here.
    grad[i, b] += (weight + weight) * diff


def dtw_cell(cost, steps, x, y, b, i, k):
    """Classic DTW and warping path length, keeping only three anti-diagonals.

    cost, steps   (3, T, N): anti-diagonal k lives in slot k % 3, indexed by row i.
    Ties are broken in the order (i-1, j), (i, j-1), (i-1, j-1), as in the PyTorch version.
    """
    j = k - i
    diff = x[i, b] - y[j, b]
    best = np.float32(math.inf)
    length = np.float32(0.0)
    if k == 0:
        best = np.float32(0.0)
    if i > 0:
        best = cost[(k - 1) % 3, i - 1, b]
        length = steps[(k - 1) % 3, i - 1, b]
    if j > 0 and cost[(k - 1) % 3, i, b] < best:
        best = cost[(k - 1) % 3, i, b]
        length = steps[(k - 1) % 3, i, b]
    if i > 0 and j > 0 and cost[(k - 2) % 3, i - 1, b] < best:
        best = cost[(k - 2) % 3, i - 1, b]
        length = steps[(k - 2) % 3, i - 1, b]
    cost[k % 3, i, b] = diff * diff + best
    steps[k % 3, i, b] = length + np.float32(1.0)
