"""Time and memory of one training step at real size (61 channels, 1000 samples, batch 30).

Run it before the first real training: it tells which loss.dtw_chunk to use and
how long an epoch will take. No data is needed.

    python scripts/colab/check_gpu_speed.py
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
warnings.filterwarnings("ignore")

import torch

from dhveegnet.config import load_config
from dhveegnet.losses.softdtw import resolve_backend
from dhveegnet.losses.vae import total_loss
from dhveegnet.models.build import build_model

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="cuda")
parser.add_argument("--channels", type=int, default=61)
parser.add_argument("--samples", type=int, default=1000)
parser.add_argument("--batch", type=int, default=30)
parser.add_argument("--segments", type=int, default=12000, help="training segments, for the estimate")
parser.add_argument("--chunks", type=int, nargs="+", default=[512, 2048])
parser.add_argument("--backend", default="auto", help="soft-DTW backend: auto, cuda or torch")
args = parser.parse_args()
if args.device == "cuda" and not torch.cuda.is_available():
    sys.exit("No GPU: in Colab choose Runtime > Change runtime type > GPU")
device = torch.device(args.device)
cuda = device.type == "cuda"
if cuda:
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    print(torch.cuda.get_device_name(0), f"{total:.1f} GB")

print("soft-DTW backend:", resolve_backend(torch.zeros(1, device=device), args.backend))

for kind in ("hveegnet", "dhveegnet"):
    for chunk in args.chunks:
        cfg = load_config(overrides={"model.type": kind, "loss.dtw_chunk": chunk,
                                     "loss.dtw_backend": args.backend})
        try:
            model = build_model(cfg, args.channels, args.samples).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            x = torch.randn(args.batch, 1, args.channels, args.samples, device=device) * 10
            for step in range(2):               # the first step only warms up
                if cuda:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                start = time.time()
                loss, _ = total_loss(model, x, model(x), cfg["loss"])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if cuda:
                    torch.cuda.synchronize()
                seconds = time.time() - start
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else float("nan")
            epoch = seconds * args.segments / args.batch / 60
            print(f"{kind:10s} dtw_chunk={chunk:5d}  step {seconds:6.2f}s  peak {peak:5.1f} GB  "
                  f"epoch ~{epoch:6.1f} min  80 epochs ~{epoch * 80 / 60:6.1f} h", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"{kind:10s} dtw_chunk={chunk:5d}  out of memory")
        finally:
            model = optimizer = x = loss = None
            if cuda:
                torch.cuda.empty_cache()
