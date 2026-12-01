"""Command line: ``python -m freshdistill {prepare,train,report,evaluate}``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _setup(args: argparse.Namespace):
    from . import config

    return config.setup(args.config, root=args.root, max_gpu_hours=getattr(args, "max_gpu_hours", None))


def cmd_prepare(args: argparse.Namespace) -> None:
    from .prepare import prepare_and_audit

    _setup(args)
    prepare_and_audit()


def cmd_train(args: argparse.Namespace) -> None:
    """Baseline on the selection splits -> campaign -> campaign report -> remaining baseline splits -> report."""
    from .baseline import run_queue
    from .campaign import run_campaign
    from .campaign_report import campaign_report
    from .prepare import prepare_and_audit
    from .report import report

    ctx = _setup(args)
    prepare_and_audit()
    run_queue(seeds=[s for s in ctx.seeds if s in ctx.cfg["selection_splits"]])
    run_campaign()
    campaign_report()
    run_queue()  # remaining splits; finished runs are skipped
    report()


def cmd_report(args: argparse.Namespace) -> None:
    from .campaign_report import campaign_report
    from .report import report

    ctx = _setup(args)
    report()
    campaign_report()
    print("Results in", ctx.results_root)


def cmd_evaluate(args: argparse.Namespace) -> None:
    from .evaluate import evaluate_checkpoint

    split = None if args.split == "all" else int(args.split)
    result = evaluate_checkpoint(args.model, args.checkpoint, args.data_root, split=split, part=args.part, tta=args.tta)
    predictions = result.pop("predictions")
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.out, index=False)
        print("Predictions written to", args.out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="freshdistill", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument(
            "--config", default=None, help="profile in configs/ or a YAML path (default: $FD_PROFILE or full)"
        )
        p.add_argument("--root", default=None, help="output root (default: $FD_ROOT, Drive on Colab, else ./outputs)")

    p = sub.add_parser("prepare", help="download and prepare the datasets")
    add_common(p)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("train", help="run the full, resumable experiment")
    add_common(p)
    p.add_argument("--max-gpu-hours", type=float, default=None, help="override the configured training budget")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("report", help="build tables, figures and summaries from finished runs")
    add_common(p)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("evaluate", help="evaluate a checkpoint")
    p.add_argument("--model", required=True, help="model key, e.g. mnv3_small (see freshdistill.models.MODEL_IDS)")
    p.add_argument("--checkpoint", required=True, help="path to a .pt state dict")
    p.add_argument(
        "--data-root",
        default="outputs/_scratch/full",
        help="prepared data folder with manifest.csv (and splits/ unless --split all)",
    )
    p.add_argument("--split", default="0", help="split index 0-4, or 'all' for every crop in manifest.csv")
    p.add_argument("--part", default="test", choices=("train", "val", "cal", "test"))
    p.add_argument("--tta", action="store_true", help="average predictions over flips")
    p.add_argument("--out", default=None, help="optional CSV for per-crop predictions")
    p.set_defaults(func=cmd_evaluate)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
