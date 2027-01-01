"""GPU logic check: short functional tests, no training and no data.

    python scripts/colab/check_gpu_logic.py            (needs an NVIDIA GPU)
    python scripts/colab/check_gpu_logic.py --device cpu --quick
"""
import argparse
import sys
import tempfile
import traceback
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
warnings.filterwarnings("ignore")

import torch

from dhveegnet.config import load_config
from dhveegnet.evaluation.evaluate import pca_hook
from dhveegnet.interpretation.pca import fit_pca
from dhveegnet.losses.softdtw import dtw, soft_dtw
from dhveegnet.losses.vae import total_loss
from dhveegnet.models.build import build_model, load_checkpoint
from dhveegnet.models.compress import load_pca

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="cuda")
parser.add_argument("--quick", action="store_true", help="tiny sizes, to try the script on a CPU")
args = parser.parse_args()
if args.device == "cuda" and not torch.cuda.is_available():
    sys.exit("No GPU: in Colab choose Runtime > Change runtime type > GPU")
device = torch.device(args.device)
C, T, B = (8, 100, 2) if args.quick else (61, 1000, 4)
print("torch", torch.__version__, "| device", device,
      "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")


def config(kind, prior="gaussian"):
    overrides = {"model.type": "hveegnet" if kind == "hveegnet" else "dhveegnet", "model.prior": prior}
    if kind != "hveegnet":
        overrides["model.bottleneck"] = kind
        if kind == "pca":
            overrides["model.pca_file"] = "unused"
        if args.quick:
            overrides.update({"model.latents.z1": {"layout": "flat", "dim": 6},
                              "model.latents.z2": {"layout": "matrix", "rows": 4, "cols": 6},
                              "model.latents.z3": {"layout": "matrix", "rows": 5, "cols": 7}})
    return load_config(overrides=overrides)


def model_step(kind, prior="gaussian"):
    cfg = config(kind, prior)
    torch.manual_seed(0)
    model = build_model(cfg, C, T, initialise=False).to(device)
    x = torch.randn(B, 1, C, T, device=device) * 10
    out = model(x)
    assert out.x_hat.shape == x.shape and out.x_hat.device.type == device.type
    loss, _ = total_loss(model, x, out, cfg["loss"])
    loss.backward()
    bad = [n for n, p in model.named_parameters()
           if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    assert not bad, f"missing or non-finite gradients: {bad[:5]}"
    torch.optim.AdamW(model.parameters(), lr=1e-3).step()


def softdtw_matches_cpu():
    x, y = torch.randn(40, 120) * 5, torch.randn(40, 120) * 5
    a = x.clone().requires_grad_(True)
    b = x.to(device).requires_grad_(True)
    va = soft_dtw(a, y, chunk=16)
    vb = soft_dtw(b, y.to(device), chunk=16)
    va.sum().backward()
    vb.sum().backward()
    torch.testing.assert_close(vb.detach().cpu(), va.detach(), rtol=1e-4, atol=1e-2)
    torch.testing.assert_close(b.grad.cpu(), a.grad, rtol=1e-3, atol=1e-2)
    c1, l1 = dtw(x, y)
    c2, l2 = dtw(x.to(device), y.to(device))
    torch.testing.assert_close(c2.cpu(), c1, rtol=1e-4, atol=1e-2)
    assert (l2.cpu() == l1).float().mean() > 0.99


def pca_on_device():
    torch.manual_seed(0)
    model = build_model(config("hveegnet"), C, T).to(device).eval()
    batches = []
    with torch.no_grad():
        for _ in range(3):
            h1, h2, h3 = model.encoder(torch.randn(B, 1, C, T, device=device))
            batches.append({"h1": h1, "h2": h2, "h3": h3})
    levels = fit_pca(batches, {"h1": "flat", "h2": "matrix", "h3": "matrix"}, max_components=32)
    specs = config("linear")["model"]["latents"]
    dims = {"h1": dict(specs["z1"]), "h2": specs["z2"], "h3": specs["z3"]}
    dims["h1"]["dim"] = min(dims["h1"]["dim"], 32)
    with torch.no_grad():
        model(torch.randn(B, 1, C, T, device=device), feature_hook=pca_hook(levels, dims, device))
    compact = build_model(config("pca"), C, T, initialise=False)
    if args.quick:
        load_pca(compact.encode_z["z2"].mean, compact.expand_z["z2"], levels["h2"], True)
    # Randomised PCA used for very long flat vectors.
    fit_pca([{"h2": batches[0]["h2"]}], {"h2": "flat"}, max_components=8)


def checkpoint_roundtrip():
    cfg = config("linear", "gmm")
    torch.manual_seed(0)
    model = build_model(cfg, C, T, initialise=False).to(device).eval()
    x = torch.randn(2, 1, C, T, device=device)
    with torch.no_grad():
        before = model(x).x_hat
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "m.pt"
        torch.save({"model": model.state_dict(), "config": cfg, "n_channels": C, "n_samples": T}, path)
        again, _ = load_checkpoint(path, device)
        with torch.no_grad():
            torch.testing.assert_close(again(x).x_hat, before)


tests = {"soft-DTW and DTW equal on GPU and CPU": softdtw_matches_cpu,
         "hveegnet train step": lambda: model_step("hveegnet"),
         "dhveegnet linear train step": lambda: model_step("linear"),
         "dhveegnet mlp train step": lambda: model_step("mlp"),
         "dhveegnet pca modules train step": lambda: model_step("pca"),
         "dhveegnet GMM prior train step": lambda: model_step("linear", "gmm"),
         "PCA fit and post-hoc hook": pca_on_device,
         "checkpoint save and load": checkpoint_roundtrip}
failed = 0
for name, test in tests.items():
    try:
        test()
        print("PASS", name)
    except Exception:
        failed += 1
        print("FAIL", name)
        traceback.print_exc()
    if device.type == "cuda":
        torch.cuda.empty_cache()
print(f"\n{len(tests) - failed}/{len(tests)} passed")
sys.exit(1 if failed else 0)
