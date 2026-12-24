"""Strip the optimizer state from a checkpoint so it is small enough to deploy.

Usage:
    python src/export_weights.py --src runs/pathlife/weights/best.pt --dst weights/best.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path


def export(src: str, dst: str) -> Path:
    from ultralytics.utils.torch_utils import strip_optimizer

    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    strip_optimizer(src, dst)
    return Path(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True)
    p.add_argument("--dst", default="weights/best.pt")
    a = p.parse_args()
    out = export(a.src, a.dst)
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")
