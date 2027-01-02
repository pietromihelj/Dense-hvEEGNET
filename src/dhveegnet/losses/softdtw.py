"""Soft-DTW and DTW, vectorised over pairs and anti-diagonals.

Soft-DTW has two backends with the same result: numba-cuda kernels for NVIDIA GPUs
(softdtw_cuda.py, used by default on CUDA tensors) and plain PyTorch, which also
runs on CPU and is the reference the kernels are tested against.

Same definition as the implementation used by hvEEGNet (Maghoumi): squared
distance between samples, soft minimum with temperature gamma, no normalisation.

Memory: one accumulated-cost matrix per pair, pairs x T x T float32. The gradient
is computed in closed form right after the forward pass, chunk by chunk, so the
peak is ``chunk * T * T * 4`` bytes (chunk=512, T=1000 -> about 2 GB).
"""
from __future__ import annotations

import functools
import warnings

import torch

INF = float("inf")


def _span(k: int, t: int):
    """Rows i on anti-diagonal k (j = k - i): lo <= i < hi."""
    return max(0, k - t + 1), min(k, t - 1) + 1


def _cost(x, y_rev, k, t):
    lo, hi = _span(k, t)
    # y[k - i] read from the reversed signal as a contiguous slice.
    return x[:, lo:hi] - y_rev[:, t - 1 - k + lo: t - 1 - k + hi]


def _predecessors(prev1, prev2, lo, hi):
    """Buffers are indexed by i+1: returns r[i-1,j], r[i,j-1], r[i-1,j-1]."""
    return prev1[:, lo:hi], prev1[:, lo + 1:hi + 1], prev2[:, lo:hi]


def _forward(x, y, gamma, keep):
    n, t = x.shape
    y_rev = y.flip(1)
    prev2 = x.new_full((n, t + 1), INF)
    prev1 = x.new_full((n, t + 1), INF)
    prev2[:, 0] = 0.0                      # virtual cell r[-1,-1]
    diagonals = []
    for k in range(2 * t - 1):
        lo, hi = _span(k, t)
        stack = torch.stack(_predecessors(prev1, prev2, lo, hi))
        r = _cost(x, y_rev, k, t) ** 2 - gamma * torch.logsumexp(-stack / gamma, dim=0)
        cur = x.new_full((n, t + 1), INF)
        cur[:, lo + 1:hi + 1] = r
        prev2, prev1 = prev1, cur
        if keep:
            diagonals.append(r)
    return prev1[:, t], diagonals


def _gradient(x, y, gamma, diagonals):
    """d softDTW / dx, by propagating the alignment weights E backwards."""
    n, t = x.shape
    y_rev = y.flip(1)

    def padded(k):
        buf = x.new_full((n, t + 1), INF)
        if k >= 0:
            lo, hi = _span(k, t)
            buf[:, lo + 1:hi + 1] = diagonals[k]
        elif k == -2:
            buf[:, 0] = 0.0
        return buf

    grad = torch.zeros_like(x)
    e0 = x.new_zeros((n, t + 1))           # weights on diagonal k (indexed by i+1)
    e1 = x.new_zeros((n, t + 1))           # diagonal k-1
    e2 = x.new_zeros((n, t + 1))           # diagonal k-2
    e0[:, t] = 1.0
    buf1, buf2 = padded(2 * t - 3), padded(2 * t - 4)
    for k in range(2 * t - 2, -1, -1):
        lo, hi = _span(k, t)
        e = e0[:, lo + 1:hi + 1]
        grad[:, lo:hi] += 2.0 * e * _cost(x, y_rev, k, t)
        w = torch.softmax(-torch.stack(_predecessors(buf1, buf2, lo, hi)) / gamma, dim=0)
        e1[:, lo:hi] += e * w[0]           # to (i-1, j)
        e1[:, lo + 1:hi + 1] += e * w[1]   # to (i, j-1)
        e2[:, lo:hi] += e * w[2]           # to (i-1, j-1)
        e0, e1, e2 = e1, e2, e0.zero_()
        buf1, buf2 = buf2, padded(k - 3)
    return grad


@functools.lru_cache(maxsize=None)
def _cuda_kernels():
    """(module, None), or (None, reason) when the kernels cannot be used."""
    try:
        from numba import cuda

        if not cuda.is_available():
            return None, "numba finds no CUDA device"
        from . import softdtw_cuda
        return softdtw_cuda, None
    except ImportError as error:
        return None, str(error)


def resolve_backend(x, backend: str = "auto") -> str:
    """'cuda' or 'torch' for the tensor ``x``."""
    if backend == "torch" or (backend == "auto" and not x.is_cuda):
        return "torch"
    if backend not in ("auto", "cuda"):
        raise ValueError(f"unknown soft-DTW backend {backend!r}")
    if not x.is_cuda:
        raise ValueError("the cuda soft-DTW backend needs CUDA tensors")
    module, reason = _cuda_kernels()
    if module is not None:
        return "cuda"
    if backend == "cuda":
        raise RuntimeError(f"cuda soft-DTW is not available: {reason}")
    warnings.warn(f"soft-DTW falls back to the slow PyTorch backend ({reason}). "
                  'Install numba-cuda[cu12] or [cu13], matching the CUDA version of torch.')
    return "torch"


class _SoftDTW(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, gamma, chunk, backend):
        need_grad = ctx.needs_input_grad[0]
        if ctx.needs_input_grad[1]:
            raise NotImplementedError("soft-DTW gradient is only provided for the first argument")
        values, grads = [], []
        for start in range(0, x.shape[0], chunk):
            xc, yc = x[start:start + chunk], y[start:start + chunk]
            if backend == "cuda":
                value, grad = _cuda_kernels()[0].soft_dtw_chunk(xc, yc, gamma, need_grad)
            else:
                value, diagonals = _forward(xc, yc, gamma, keep=need_grad)
                grad = _gradient(xc, yc, gamma, diagonals) if need_grad else None
                del diagonals
            values.append(value)
            if need_grad:
                grads.append(grad)
        ctx.grad_x = torch.cat(grads) if need_grad else None
        return torch.cat(values)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output[:, None] * ctx.grad_x, None, None, None, None


def soft_dtw(x, y, gamma: float = 1.0, chunk: int = 512, backend: str = "auto"):
    """x, y: (N, T). Returns (N,). Differentiable with respect to x."""
    if gamma <= 0:
        raise ValueError("gamma must be positive; use dtw() for the hard version")
    return _SoftDTW.apply(x.float(), y.float().detach(), float(gamma), int(chunk),
                          resolve_backend(x, backend))


@torch.no_grad()
def dtw(x, y, chunk: int = 512, backend: str = "auto"):
    """Classic DTW. Returns (accumulated cost, warping path length), each (N,)."""
    if resolve_backend(x, backend) == "cuda":
        # Only three anti-diagonals are kept, so all pairs fit in one go.
        return _cuda_kernels()[0].dtw_chunk(x.float(), y.float())
    costs, lengths = [], []
    for start in range(0, x.shape[0], chunk):
        xc, yc = x[start:start + chunk].float(), y[start:start + chunk].float()
        n, t = xc.shape
        y_rev = yc.flip(1)
        r1 = xc.new_full((n, t + 1), INF)
        r2 = xc.new_full((n, t + 1), INF)
        r2[:, 0] = 0.0
        l1 = xc.new_zeros((n, t + 1))
        l2 = xc.new_zeros((n, t + 1))
        for k in range(2 * t - 1):
            lo, hi = _span(k, t)
            best, which = torch.stack(_predecessors(r1, r2, lo, hi)).min(dim=0)
            length = torch.stack(_predecessors(l1, l2, lo, hi)).gather(0, which[None])[0] + 1
            cur = xc.new_full((n, t + 1), INF)
            cur[:, lo + 1:hi + 1] = _cost(xc, y_rev, k, t) ** 2 + best
            cur_len = xc.new_zeros((n, t + 1))
            cur_len[:, lo + 1:hi + 1] = length
            r2, r1, l2, l1 = r1, cur, l1, cur_len
        costs.append(r1[:, t])
        lengths.append(l1[:, t])
    return torch.cat(costs), torch.cat(lengths)
