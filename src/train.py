"""Train a YOLO detector so that an interrupted run (e.g. Colab limits) can be resumed.

Checkpoints go to ``<project>/<name>/weights``: ``last.pt`` is rewritten every epoch and
``epoch<N>.pt`` is kept every ``--save-period`` epochs. Point ``--project`` at Google Drive
and simply run the same command again after a disconnect: if an unfinished ``last.pt`` is
found, training continues from it (optimizer, scheduler and epoch counter included).

Usage:
    python src/train.py --data data/rdd2022/data.yaml --project /content/drive/MyDrive/pathlife/runs
"""
from __future__ import annotations

import argparse
from pathlib import Path


def is_finished(ckpt_path: Path) -> bool:
    """A finished run has its optimizer stripped and ``epoch == -1`` in the checkpoint."""
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # our own file
    return ckpt.get("epoch", -1) == -1 or ckpt.get("optimizer") is None


def train(args: argparse.Namespace, callbacks: dict | None = None) -> Path:
    """Start or resume training; returns the path of ``best.pt``."""
    import torch
    from ultralytics import YOLO

    run_dir = Path(args.project).resolve() / args.name
    weights_dir = run_dir / "weights"
    last, best = weights_dir / "last.pt", weights_dir / "best.pt"

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        print("WARNING: no GPU in use. Training a YOLO model on CPU will be very slow.")

    def attach(model: YOLO) -> None:
        for event, fn in (callbacks or {}).items():
            model.add_callback(event, fn)

    if last.exists():
        if is_finished(last):
            print(f"Training already completed: {best}")
            return best
        print(f"Resuming from {last}")
        model = YOLO(str(last))
        attach(model)
        model.train(resume=True, device=device)
        return best

    data = Path(args.data)
    if not data.is_file():
        raise SystemExit(f"Dataset config not found: {data}. Run src/preprocessing.py first.")
    print(f"Starting a new run in {run_dir}")
    model = YOLO(args.model)
    attach(model)
    model.train(
        data=str(data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        workers=args.workers,
        cache=args.cache or False,
        device=device,
        project=str(run_dir.parent),
        name=args.name,
        exist_ok=True,
        save_period=args.save_period,
        seed=args.seed,
        deterministic=True,
        plots=not args.no_plots,
    )
    return best


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/rdd2022/data.yaml", help="dataset YAML from preprocessing.py")
    p.add_argument("--model", default="yolov8m.pt", help="starting weights (any Ultralytics detector)")
    p.add_argument("--project", default="runs", help="folder for runs; use a Drive path on Colab")
    p.add_argument("--name", default="pathlife")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--save-period", type=int, default=5, help="also keep a snapshot every N epochs (epoch0.pt, epoch5.pt, ...; zero-based)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16, help="-1 = auto")
    p.add_argument("--patience", type=int, default=30, help="early-stopping patience (epochs)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--cache", choices=["ram", "disk"], help="cache images (ram needs lots of memory)")
    p.add_argument("--device", help="e.g. 0 or cpu (default: GPU if available)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    print(f"best weights: {train(parse_args())}")
