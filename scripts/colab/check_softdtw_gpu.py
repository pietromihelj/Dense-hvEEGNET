"""Soft-DTW on the GPU: are the CUDA kernels right, and how much faster are they?

    pip install "numba-cuda[cu13]"
    python scripts/colab/check_softdtw_gpu.py

The reference is the PyTorch backend, itself tested against a naive implementation.
No data and no training. ``--no-speed`` runs the correctness checks only.
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch

from dhveegnet.losses.softdtw import resolve_backend, soft_dtw

parser = argparse.ArgumentParser()
parser.add_argument("--no-speed", action="store_true")
args = parser.parse_args()
if not torch.cuda.is_available():
    sys.exit("No GPU: in Colab choose Runtime > Change runtime type > GPU")
device = torch.device("cuda")
print("torch", torch.__version__, "|", torch.cuda.get_device_name(0))
resolve_backend(torch.zeros(1, device=device), "cuda")        # fails here with the reason


def run(x, y, gamma, chunk, backend):
    x = x.clone().requires_grad_(True)
    value = soft_dtw(x, y, gamma, chunk=chunk, backend=backend)
    value.sum().backward()
    return value.detach(), x.grad


#        pairs, length, gamma, chunk, amplitude
CASES = [(1, 1, 1.0, 8, 1.0), (1, 2, 1.0, 8, 1.0), (5, 37, 1.0, 2, 5.0), (70, 64, 1.0, 512, 5.0),
         (33, 65, 0.1, 16, 5.0), (40, 250, 1.0, 512, 10.0), (3, 1000, 1.0, 512, 10.0),
         (3, 1000, 1.0, 512, 100.0), (8, 1300, 1.0, 512, 5.0)]
failed = 0
for pairs, length, gamma, chunk, amplitude in CASES:
    name = f"pairs={pairs:3d} T={length:5d} gamma={gamma} chunk={chunk:3d} amplitude={amplitude}"
    try:
        torch.manual_seed(0)
        x = torch.randn(pairs, length, device=device) * amplitude
        y = torch.randn(pairs, length, device=device) * amplitude
        v_ref, g_ref = run(x, y, gamma, chunk, "torch")
        v, g = run(x, y, gamma, chunk, "cuda")
        v_err = ((v - v_ref).abs() / v_ref.abs().clamp_min(1.0)).max().item()
        g_err = ((g - g_ref).abs().max() / g_ref.abs().max().clamp_min(1.0)).item()
        ok = v_err < 1e-4 and g_err < 1e-3
        failed += not ok
        print("PASS" if ok else "FAIL", name, f"| value error {v_err:.1e} gradient error {g_err:.1e}")
    except Exception:
        failed += 1
        print("FAIL", name)
        traceback.print_exc()
print(f"\n{len(CASES) - failed}/{len(CASES)} passed")

if not args.no_speed and not failed:
    # One training batch: 30 segments x 61 channels, 1000 samples.
    torch.manual_seed(0)
    x = torch.randn(1830, 1000, device=device) * 10
    y = torch.randn(1830, 1000, device=device) * 10
    print("\nsoft-DTW value + gradient, 1830 pairs x 1000 samples")
    for backend, chunk in (("torch", 1024), ("cuda", 512), ("cuda", 1024), ("cuda", 2048)):
        try:
            if backend == "cuda":
                run(x[:2], y[:2], 1.0, 2, backend)                 # compile before timing
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.time()
            run(x, y, 1.0, chunk, backend)
            torch.cuda.synchronize()
            print(f"{backend:5s} chunk={chunk:5d}  {time.time() - start:6.2f} s  "
                  f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:5.1f} GB", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"{backend:5s} chunk={chunk:5d}  out of memory")
sys.exit(1 if failed else 0)
