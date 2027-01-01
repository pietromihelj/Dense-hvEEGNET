"""Command line: python -m dhveegnet <command> --help"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config, parse_set


def _config_args(p):
    p.add_argument("--config", nargs="+", default=[], help="YAML files, applied in order")
    p.add_argument("--set", nargs="+", default=[], metavar="key=value")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dhveegnet")
    sub = parser.add_subparsers(dest="command", required=True)
    _config_args(sub.add_parser("prepare", help="raw recordings -> cache of segments"))
    _config_args(sub.add_parser("train", help="train one model"))
    p = sub.add_parser("pca", help="PCA of h1/h2/h3 of a trained baseline")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-components", type=int, default=512)
    p.add_argument("--device", default="cuda")
    _config_args(p)
    p = sub.add_parser("evaluate", help="metrics and latent diagnostics of a checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--cache", help="evaluate on another prepared cache with the same channels")
    p.add_argument("--out")
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("sweep", help="run all experiments of a sweep file")
    p.add_argument("sweep")
    p.add_argument("--set", nargs="+", default=[], metavar="key=value")
    p = sub.add_parser("suggest-sweep", help="write sweep points from a scree.json")
    p.add_argument("--scree", required=True)
    p.add_argument("--template", required=True, help="sweep YAML whose points are replaced")
    p.add_argument("--out", required=True)
    p = sub.add_parser("report", help="tables, figures and report.md")
    p.add_argument("--experiments", default="experiments")
    p.add_argument("--out", default="reports")
    p = sub.add_parser("lemon-channels", help="count missing channels in a LEMON download")
    p.add_argument("root")
    args = parser.parse_args(argv)

    if args.command == "prepare":
        from .data.prepare import prepare

        info = prepare(load_config(args.config, parse_set(args.set)))
        print(json.dumps({k: info[k] for k in ("n_segments", "n_channels", "subjects_per_split",
                                               "segments_per_split")}, indent=2))
        print(f"dropped recordings: {len(info['dropped_recordings'])}, rejected segments: "
              f"{sum(r['count'] for r in info['rejected_segments'])}")
    elif args.command == "train":
        from .training.trainer import train

        train(load_config(args.config, parse_set(args.set)))
    elif args.command == "pca":
        from .interpretation.pca import run_pca

        cfg = load_config(args.config, parse_set(args.set))
        scree = run_pca(args.checkpoint, args.out, cfg["model"]["latents"], device=args.device,
                        max_components=args.max_components)
        for name, level in scree.items():
            for key in ("all", "rows", "cols"):
                if key in level:
                    print(name, key, "components needed", level[key]["needed"], "elbow", level[key]["elbow"])
    elif args.command == "evaluate":
        from .evaluation.evaluate import evaluate

        summary = evaluate(args.checkpoint, args.split, args.device, args.cache, args.out)
        print(json.dumps(summary["reconstruction"], indent=2))
    elif args.command == "sweep":
        from .training.orchestrator import run_sweep

        status = run_sweep(args.sweep, parse_set(args.set))
        failed = [s for s in status if s["state"] != "done"]
        print(f"{len(status) - len(failed)} steps done, {len(failed)} failed")
        raise SystemExit(1 if failed else 0)
    elif args.command == "suggest-sweep":
        import yaml

        from .training.orchestrator import load_sweep, suggest_points

        sweep = load_sweep(args.template)
        cfg = load_config(sweep["base_config"], sweep.get("overrides", {}))
        layouts = {z: spec["layout"] for z, spec in cfg["model"]["latents"].items()}
        sweep["points"] = suggest_points(json.loads(Path(args.scree).read_text()), layouts)
        Path(args.out).write_text(yaml.safe_dump(sweep, sort_keys=False), encoding="utf-8")
        print(f"written {args.out}: check the points before running it")
    elif args.command == "report":
        from .evaluation.report import make_report

        print(make_report(args.experiments, args.out))
    elif args.command == "lemon-channels":
        from .data.lemon import channel_report

        print(json.dumps(channel_report(args.root), indent=2))


if __name__ == "__main__":
    main()
