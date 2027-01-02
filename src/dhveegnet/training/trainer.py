"""Training loop with checkpoints, resume and monitoring.

Run folder: config.yaml, status.json, metrics.csv, last.pt, best.pt, tb/ (TensorBoard).
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from ..config import save_config
from ..data.dataset import Segments, loader
from ..losses.vae import total_loss
from ..models.build import build_model, count_parameters
from ..utils import code_version, environment, resolve_device, seed_everything, write_json


def run_dir(cfg: dict) -> Path:
    return Path(cfg["experiment"]["dir"]) / cfg["experiment"]["name"]


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _recon_figure(x, x_hat, sfreq):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(4, x.shape[0])
    t = np.arange(x.shape[1]) / sfreq
    fig, axes = plt.subplots(n, 1, figsize=(9, 2 * n), sharex=True, squeeze=False)
    for i, ax in enumerate(axes[:, 0]):
        ax.plot(t, x[i], lw=0.8, label="original")
        ax.plot(t, x_hat[i], lw=0.8, label="reconstructed")
        ax.set_ylabel(f"channel {i}")
    axes[0, 0].legend(loc="upper right")
    axes[-1, 0].set_xlabel("seconds")
    fig.tight_layout()
    return fig


class Trainer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        t = cfg["training"]
        seed_everything(cfg["experiment"]["seed"])
        self.device = resolve_device(t["device"])
        self.dir = run_dir(cfg)
        self.dir.mkdir(parents=True, exist_ok=True)

        cache = cfg["data"]["cache"]
        classes = cfg["data"]["classes"]
        train_set = Segments(cache, "train", classes=classes)
        val_set = Segments(cache, "val", t["max_val_segments"], classes)
        self.info = train_set.info
        workers = t["num_workers"]
        self.train_loader = loader(train_set, t["batch_size"], True, workers, cfg["experiment"]["seed"])
        self.val_loader = loader(val_set, t["batch_size"], False, workers)

        last = self.dir / "last.pt"
        self.resume = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else None
        if self.resume is not None:
            saved = {k: self.resume["config"][k] for k in ("data", "model", "loss")}
            if saved != {k: cfg[k] for k in saved}:
                raise RuntimeError(f"{last} was made with a different data/model/loss config; "
                                   "change experiment.name or delete the run folder")
        self.model = build_model(cfg, self.info["n_channels"], self.info["n_samples"],
                                 initialise=self.resume is None).to(self.device)
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable, lr=t["lr"], weight_decay=t["weight_decay"])
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, t["lr_gamma"])
        self.epoch, self.best, self.history = 0, math.inf, []
        if self.resume is not None:
            self.model.load_state_dict(self.resume["model"])
            self.optimizer.load_state_dict(self.resume["optimizer"])
            self.scheduler.load_state_dict(self.resume["scheduler"])
            self.epoch, self.best = self.resume["epoch"], self.resume["best"]
            self.history = self.resume["history"]
            torch.set_rng_state(self.resume["rng"])

    def _checkpoint(self) -> dict:
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(), "epoch": self.epoch, "best": self.best,
                "history": self.history, "config": self.cfg, "n_channels": self.info["n_channels"],
                "n_samples": self.info["n_samples"], "channels": self.info["channels"],
                "code": code_version(), "environment": environment(), "rng": torch.get_rng_state()}

    def _status(self, state, **extra):
        write_json(self.dir / "status.json", {"run": self.cfg["experiment"]["name"], "state": state,
                                              "epoch": self.epoch, "epochs": self.cfg["training"]["epochs"],
                                              "best_val": None if math.isinf(self.best) else self.best, **extra})

    def _run_epoch(self, data, train: bool, writer) -> dict:
        t = self.cfg["training"]
        limit = t["max_train_batches"] if train else t["max_val_batches"]
        self.model.train(train)
        if train and not self.cfg["model"]["train_trunk"]:
            self.model.encoder.eval()          # keep batch-norm statistics frozen too
        sums, n = {}, 0
        start = time.time()
        for step, x in enumerate(data):
            if limit and step >= limit:
                break
            x = x.to(self.device, non_blocking=True)
            with torch.set_grad_enabled(train):
                output = self.model(x)
                loss, parts = total_loss(self.model, x, output, self.cfg["loss"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {self.epoch}, step {step}: "
                                         + ", ".join(f"{k}={v.item():.3g}" for k, v in parts.items()))
            if train:
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float("inf"))
                if not torch.isfinite(norm):
                    raise FloatingPointError(f"Non-finite gradient at epoch {self.epoch}, step {step}")
                self.optimizer.step()
                parts["grad_norm"] = norm
                global_step = self.epoch * len(data) + step
                if step % t["log_every"] == 0:
                    for k, v in parts.items():
                        writer.add_scalar(f"step/{k}", v.item(), global_step)
                    done = step + 1
                    total = min(len(data), limit or len(data))
                    eta = (time.time() - start) / done * (total - done)
                    print(f"  epoch {self.epoch + 1} step {done}/{total} loss {loss.item():.1f} "
                          f"recon {parts['recon'].item():.1f} "
                          + "".join(f"{k[6:]} {v.item():.1f} " for k, v in parts.items() if k.startswith("recon_"))
                          + f"kl {parts['kl'].item():.1f} "
                          f"epoch ETA {eta / 60:.1f} min", flush=True)
                    self._status("running", step=done, steps=total, epoch_eta_seconds=eta,
                                 loss=loss.item())
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v.item() * len(x)
            n += len(x)
        return {k: v / n for k, v in sums.items()}

    @torch.no_grad()
    def _plot(self, writer):
        self.model.eval()
        x = next(iter(self.val_loader))[:1].to(self.device)
        x_hat = self.model(x, sample=False).x_hat
        fig = _recon_figure(x[0, 0].cpu().numpy(), x_hat[0, 0].cpu().numpy(), self.info["sfreq"])
        writer.add_figure("reconstruction", fig, self.epoch)

    def fit(self) -> dict:
        t = self.cfg["training"]
        save_config(self.cfg, self.dir / "config.yaml")
        writer = SummaryWriter(self.dir / "tb")
        params = count_parameters(self.model)
        print(f"[{self.cfg['experiment']['name']}] device={self.device} parameters={params}", flush=True)
        started = time.time()
        try:
            while self.epoch < t["epochs"]:
                tick = time.time()
                if self.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                # With max_train_batches every epoch draws its own subset, also after a resume.
                self.train_loader.generator.manual_seed(self.cfg["experiment"]["seed"] + self.epoch)
                train = self._run_epoch(self.train_loader, True, writer)
                val = self._run_epoch(self.val_loader, False, writer)
                self.scheduler.step()
                self.epoch += 1
                seconds = time.time() - tick
                memory = torch.cuda.max_memory_allocated() / 2 ** 30 if self.device.type == "cuda" else 0.0
                row = {"epoch": self.epoch, "seconds": seconds, "gpu_gb": memory,
                       "lr": self.scheduler.get_last_lr()[0],
                       **{f"train_{k}": v for k, v in train.items()},
                       **{f"val_{k}": v for k, v in val.items()}}
                self.history.append(row)
                for k, v in row.items():
                    if k != "epoch":
                        writer.add_scalar(f"epoch/{k}", v, self.epoch)
                improved = val["loss"] < self.best
                self.best = min(self.best, val["loss"])
                state = self._checkpoint()
                _atomic_save(state, self.dir / "last.pt")
                if improved:
                    _atomic_save(state, self.dir / "best.pt")
                self._write_history()
                if self.epoch % t["plot_every"] == 0 or self.epoch == t["epochs"]:
                    self._plot(writer)
                writer.flush()
                eta = seconds * (t["epochs"] - self.epoch)
                print(f"epoch {self.epoch}/{t['epochs']} train {train['loss']:.1f} val {val['loss']:.1f} "
                      f"{seconds:.0f}s gpu {memory:.1f} GB remaining {eta / 60:.0f} min", flush=True)
                self._status("running", eta_seconds=eta, gpu_gb=memory)
        except BaseException as error:
            self._status("failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            writer.close()
        summary = {"run": self.cfg["experiment"]["name"], "epochs": self.epoch, "best_val_loss": self.best,
                   "parameters": params, "seconds": time.time() - started, "code": code_version(),
                   "environment": environment()}
        write_json(self.dir / "train_summary.json", summary)
        self._status("done")
        return summary

    def _write_history(self):
        with open(self.dir / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(self.history[0]))
            writer.writeheader()
            writer.writerows(self.history)


def train(cfg: dict) -> dict:
    return Trainer(cfg).fit()
