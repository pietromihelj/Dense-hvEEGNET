"""Soft-DTW on the GPU with numba-cuda kernels (value and gradient).

One kernel launch per anti-diagonal: the cells of a diagonal do not depend on each
other, so the grid is (pairs, cells on the diagonal). The kernels are compiled the
first time they are used. Memory: one (T, T, pairs) float32 matrix per chunk.
"""
import importlib.util
import warnings

import numpy as np
import torch
from numba import cuda


def _device_cells():
    """A private copy of softdtw_cells, so that the module the tests run on CPU is untouched."""
    spec = importlib.util.find_spec(__package__ + ".softdtw_cells")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # share() is called by backward_cell: it must be a device function under its own name.
    module.share = cuda.jit(device=True)(module.share)
    return module


_cells = _device_cells()
forward_cell = cuda.jit(device=True)(_cells.forward_cell)
backward_cell = cuda.jit(device=True)(_cells.backward_cell)
dtw_cell = cuda.jit(device=True)(_cells.dtw_cell)

# Short anti-diagonals make small grids by construction: one warning per size is only noise.
warnings.filterwarnings("ignore", message="Grid size .* low occupancy")

THREADS = (32, 8)          # (pairs, cells): a warp reads consecutive pairs


def forward_diagonal(R, x, y, k, lo, length, gamma):
    b, p = cuda.grid(2)
    if b < x.shape[1] and p < length:
        forward_cell(R, x, y, b, lo + p, k, gamma)


def backward_diagonal(R, E, grad, x, y, k, lo, length, gamma):
    b, p = cuda.grid(2)
    if b < x.shape[1] and p < length:
        backward_cell(R, E, grad, x, y, b, lo + p, k, gamma)


def dtw_diagonal(cost, steps, x, y, k, lo, length):
    b, p = cuda.grid(2)
    if b < x.shape[1] and p < length:
        dtw_cell(cost, steps, x, y, b, lo + p, k)


forward_kernel = cuda.jit(forward_diagonal)
dtw_kernel = cuda.jit(dtw_diagonal)
backward_kernel = cuda.jit(backward_diagonal)


def _diagonals(t):
    for k in range(2 * t - 1):
        lo = max(0, k - t + 1)
        yield k, lo, min(k, t - 1) + 1 - lo


def _grid(n, length):
    return ((n + THREADS[0] - 1) // THREADS[0], (length + THREADS[1] - 1) // THREADS[1])


def soft_dtw_chunk(x, y, gamma, need_grad):
    """x, y: (N, T) float32 CUDA tensors. Returns (values, grad or None)."""
    n, t = x.shape
    # detach: when a chunk has one pair (or T = 1), contiguous() returns a view of x,
    # which still requires grad, and numba cannot read such a tensor.
    xt, yt = x.detach().t().contiguous(), y.detach().t().contiguous()
    r = torch.empty((t, t, n), dtype=torch.float32, device=x.device)
    torch.cuda.synchronize()
    R, X, Y = (cuda.as_cuda_array(a) for a in (r, xt, yt))
    gamma = np.float32(gamma)
    for k, lo, length in _diagonals(t):
        forward_kernel[_grid(n, length), THREADS](R, X, Y, k, lo, length, gamma)
    grad = None
    if need_grad:
        e = torch.zeros((3, t, n), dtype=torch.float32, device=x.device)
        grad = torch.zeros((t, n), dtype=torch.float32, device=x.device)
        torch.cuda.synchronize()
        E, G = cuda.as_cuda_array(e), cuda.as_cuda_array(grad)
        for k, lo, length in reversed(list(_diagonals(t))):
            backward_kernel[_grid(n, length), THREADS](R, E, G, X, Y, k, lo, length, gamma)
    cuda.synchronize()
    values = r[t - 1, t - 1].clone()
    return values, None if grad is None else grad.t().contiguous()


def dtw_chunk(x, y):
    """x, y: (N, T) float32 CUDA tensors. Returns (accumulated cost, path length)."""
    n, t = x.shape
    xt, yt = x.detach().t().contiguous(), y.detach().t().contiguous()
    cost = torch.empty((3, t, n), dtype=torch.float32, device=x.device)
    steps = torch.empty((3, t, n), dtype=torch.float32, device=x.device)
    torch.cuda.synchronize()
    C, S, X, Y = (cuda.as_cuda_array(a) for a in (cost, steps, xt, yt))
    for k, lo, length in _diagonals(t):
        dtw_kernel[_grid(n, length), THREADS](C, S, X, Y, k, lo, length)
    cuda.synchronize()
    last = (2 * t - 2) % 3
    return cost[last, t - 1].clone(), steps[last, t - 1].clone()
