import preprocessing as pp
from synthetic import make_raw

COUNTRIES = ["Czech", "Japan"]


def build(tmp_path, name="out", val=0.1, test=0.1, seed=42):
    raw = tmp_path / "raw"
    if not raw.exists():
        make_raw(raw)
    samples, skipped = pp.load_samples(raw, COUNTRIES)
    stats = pp.write_dataset(pp.split_samples(samples, val, test, seed), tmp_path / name)
    return stats, skipped, tmp_path / name


def stems(folder):
    return {p.stem for p in folder.iterdir()}


def test_no_leakage_between_splits(tmp_path):
    _, _, out = build(tmp_path)
    tr, va, te = (stems(out / s / "images") for s in ("train", "val", "test"))
    assert tr and va and te
    assert not (tr & va) and not (tr & te) and not (va & te)


def test_every_image_has_a_label_file(tmp_path):
    _, _, out = build(tmp_path)
    for s in ("train", "val", "test"):
        assert stems(out / s / "images") == stems(out / s / "labels")


def test_yolo_lines_are_normalised_and_clipped(tmp_path):
    _, _, out = build(tmp_path)
    n = 0
    for f in out.rglob("labels/*.txt"):
        for line in f.read_text().splitlines():
            cls, *vals = line.split()
            assert int(cls) in range(4)
            assert all(0.0 <= float(v) <= 1.0 for v in vals), line
            n += 1
    assert n > 0


def test_unused_classes_and_tiny_boxes(tmp_path):
    stats, skipped, out = build(tmp_path)
    assert skipped == 16  # las imágenes que solo tienen D43
    lines = [l for f in out.rglob("labels/*.txt") for l in f.read_text().splitlines()]
    assert sum(l.startswith("0 ") for l in lines) == 16   # D00 de las imágenes tipo 2
    assert sum(l.startswith("1 ") for l in lines) == 0    # D10 era diminuta; D44 no se usa
    assert stats["train"]["background"] >= 1


def test_split_is_deterministic_and_seed_dependent(tmp_path):
    _, _, a = build(tmp_path, "a", seed=1)
    _, _, b = build(tmp_path, "b", seed=1)
    _, _, c = build(tmp_path, "c", seed=2)
    assert stems(a / "test" / "images") == stems(b / "test" / "images")
    assert stems(a / "test" / "images") != stems(c / "test" / "images")


def test_every_country_appears_in_every_split(tmp_path):
    _, _, out = build(tmp_path)
    for s in ("train", "val", "test"):
        assert {n.split("_")[0] for n in stems(out / s / "images")} == set(COUNTRIES)


def test_data_yaml(tmp_path):
    _, _, out = build(tmp_path)
    text = (out / "data.yaml").read_text()
    assert "train: train/images" in text and "3: D40" in text
    assert "path:" not in text  # relative to the yaml, so the dataset can be moved or zipped


def test_yolo_lines_convert_back_to_the_original_pixels(tmp_path):
    """preview.read_txt es la inversa de to_yolo: las cajas vuelven a su sitio (error < 1 px)."""
    import preview

    w, h = 640, 480
    boxes = [("D00", 100.0, 50.0, 300.0, 120.0), ("D40", 400.0, 300.0, 520.0, 450.0)]
    f = tmp_path / "a.txt"
    f.write_text("".join(line + "\n" for line in pp.to_yolo(w, h, boxes)))
    for (name, *orig), (name2, *back) in zip(boxes, preview.read_txt(f, w, h)):
        assert name == name2
        assert all(abs(a - b) < 1 for a, b in zip(orig, back))
