"""Slow end-to-end check on tiny synthetic data (CPU, ~1-2 min):

    prepare -> train, killed after epoch 1 -> train again (must resume) -> evaluate -> export

Run with:  pytest -m slow
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import evaluate as ev  # noqa: E402
import export_weights  # noqa: E402
import preprocessing as pp  # noqa: E402
import train as tr  # noqa: E402
from synthetic import make_raw  # noqa: E402


class Interrupted(Exception):
    pass


@pytest.mark.slow
def test_interrupt_resume_evaluate_export(tmp_path):
    pytest.importorskip("ultralytics")
    model = Path(__file__).parent / "yolov8n.pt"
    if not model.exists():
        pytest.skip("tests/yolov8n.pt not present (not committed); copy any yolov8n.pt there")

    raw = make_raw(tmp_path / "raw", per_country=60)
    pp.write_dataset(pp.split_samples(pp.load_samples(raw, ["Czech", "Japan"])[0], 0.1, 0.1, 42), tmp_path / "ds")
    common = ["--data", str(tmp_path / "ds" / "data.yaml"), "--model", str(model),
              "--project", str(tmp_path / "runs"), "--epochs", "2", "--imgsz", "64", "--batch", "8",
              "--workers", "0", "--device", "cpu", "--save-period", "1", "--no-plots"]

    # 1) first run dies right after epoch 1 (simulates a Colab disconnect)
    def die(trainer):
        if trainer.epoch == 0:
            raise Interrupted

    with pytest.raises(Interrupted):
        tr.train(tr.parse_args(common), callbacks={"on_fit_epoch_end": die})
    weights = tmp_path / "runs" / "pathlife" / "weights"
    assert (weights / "last.pt").exists() and (weights / "epoch0.pt").exists()  # Ultralytics counts from 0
    assert not tr.is_finished(weights / "last.pt")

    # 2) the same command again resumes and finishes
    best = tr.train(tr.parse_args(common))
    assert best.exists() and tr.is_finished(weights / "last.pt")
    rows = (tmp_path / "runs" / "pathlife" / "results.csv").read_text().strip().splitlines()
    assert len(rows) == 1 + 2  # header + epochs 1 and 2, no repeated epoch

    # 3) a third call is a no-op
    assert tr.train(tr.parse_args(common)) == best

    # 4) evaluate + export
    res = ev.evaluate(str(best), str(tmp_path / "ds" / "data.yaml"), imgsz=64, batch=8,
                      device="cpu", out=str(tmp_path / "results"))
    assert 0.0 <= res["mAP50"] <= 1.0 and 0.0 <= res["best_conf_threshold"] <= 1.0
    out = export_weights.export(str(best), str(tmp_path / "w" / "best.pt"))
    assert out.exists()
