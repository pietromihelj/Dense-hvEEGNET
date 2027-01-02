"""Soft-DTW, DTW and metrics on the GPU: are they right, and how fast?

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

from dhveegnet.losses.softdtw import dtw, resolve_backend, soft_dtw
from dhveegnet.metrics import reconstruction as R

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

for pairs, length in [(1, 1), (1, 2), (5, 37), (70, 64), (3, 1000)]:
    name = f"DTW pairs={pairs:3d} T={length:5d}"
    try:
        torch.manual_seed(0)
        x = torch.randn(pairs, length, device=device) * 10
        y = torch.randn(pairs, length, device=device) * 10
        c_ref, l_ref = dtw(x, y, backend="torch")
        c, l = dtw(x, y, backend="cuda")
        c_err = ((c - c_ref).abs() / c_ref.abs().clamp_min(1.0)).max().item()
        same = (l == l_ref).float().mean().item()
        ok = c_err < 1e-4 and same > 0.99
        failed += not ok
        print("PASS" if ok else "FAIL", name, f"| cost error {c_err:.1e}, same path length {same:.1%}")
    except Exception:
        failed += 1
        print("FAIL", name)
        traceback.print_exc()

torch.manual_seed(0)
a = (torch.randn(4, 8, 1000) * 10).numpy()
b = a + torch.randn(4, 8, 1000).numpy() * 5
try:
    gpu, cpu = R.plv_mae(a, b, 250.0, "cuda"), R.plv_mae(a, b, 250.0, "cpu")
    worst = max(float(abs(gpu[k] - cpu[k]).max()) for k in cpu)
    ok = worst < 1e-3
    failed += not ok
    print("PASS" if ok else "FAIL", f"PLV MAE on GPU and CPU | largest difference {worst:.1e}")
except Exception:
    failed += 1
    print("FAIL PLV MAE")
    traceback.print_exc()
total = len(CASES) + 6
print(f"\n{total - failed}/{total} passed")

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
if not args.no_speed and not failed:
    # Evaluation metrics on one batch of 30 segments, 61 channels.
    x = (torch.randn(30, 61, 1000) * 10).numpy()
    y = x + torch.randn(30, 61, 1000).numpy()
    R.all_metrics(x[:2], y[:2], 250.0, "cuda", 2048)               # compile before timing
    for name, run_metric in (("DTW", lambda: R.normalized_dtw(x, y, "cuda", 2048)),
                             ("PLV MAE", lambda: R.plv_mae(x, y, 250.0, "cuda")),
                             ("all metrics", lambda: R.all_metrics(x, y, 250.0, "cuda", 2048))):
        torch.cuda.synchronize()
        start = time.time()
        run_metric()
        torch.cuda.synchronize()
        print(f"{name:12s} {time.time() - start:6.2f} s per batch")
sys.exit(1 if failed else 0)
