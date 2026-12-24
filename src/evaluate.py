"""Evaluate a trained detector on the held-out test split and write ``metrics.json``.

mAP is computed the standard way (very low confidence threshold, ``conf=0.001``) so it is
comparable across runs. Precision/recall/F1 are then reported at the confidence that
maximises the mean F1 over classes, which is the threshold you should use in the app.

Usage:
    python src/evaluate.py --weights weights/best.pt --data data/rdd2022/data.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def evaluate(
    weights: str,
    data: str,
    split: str = "test",
    imgsz: int = 640,
    batch: int = 16,
    conf: float = 0.001,
    iou: float = 0.6,
    device: str | None = None,
    out: str = "results",
) -> dict:
    from ultralytics import YOLO

    m = YOLO(weights).val(
        data=data, split=split, imgsz=imgsz, batch=batch, conf=conf, iou=iou, device=device,
        plots=True, project=str(Path(out).resolve()), name=f"eval_{split}", exist_ok=True,
    )
    box = m.box
    f1_mean = box.f1_curve.mean(0)          # (1000,) mean F1 over classes along confidence
    best = int(f1_mean.argmax())
    names = [m.names[int(i)] for i in box.ap_class_index]

    per_class = {
        n: {
            "precision_at_conf0.001": float(box.p[k]),
            "recall_at_conf0.001": float(box.r[k]),
            "AP50": float(box.ap50[k]),
            "AP50-95": float(box.ap[k]),
            "F1_at_best_conf": float(box.f1_curve[k, best]),
            "precision_at_best_conf": float(box.p_curve[k, best]),
            "recall_at_best_conf": float(box.r_curve[k, best]),
        }
        for k, n in enumerate(names)
    }
    result = {
        "weights": str(weights),
        "split": split,
        "imgsz": imgsz,
        "nms_iou": iou,
        "mAP50": float(box.map50),
        "mAP50-95": float(box.map),
        "best_conf_threshold": float(box.px[best]),
        "mean_F1_at_best_conf": float(f1_mean[best]),
        "mean_precision_at_best_conf": float(box.p_curve.mean(0)[best]),
        "mean_recall_at_best_conf": float(box.r_curve.mean(0)[best]),
        "per_class": per_class,
        "speed_ms_per_image": {k: float(v) for k, v in m.speed.items()},
    }
    out_file = Path(out) / f"eval_{split}" / "metrics.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nSaved: {out_file}")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default="weights/best.pt")
    p.add_argument("--data", default="data/rdd2022/data.yaml")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.6)
    p.add_argument("--device")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    evaluate(a.weights, a.data, a.split, a.imgsz, a.batch, a.conf, a.iou, a.device, a.out)
