"""Hoja de contacto para revisar a ojo las etiquetas del dataset ya convertido.

Dibuja sobre imágenes al azar (la misma cantidad de cada clase) dos capas de cajas:
  ROJO  = etiquetas YOLO (.txt), que es lo que leerá el entrenamiento
  VERDE = cajas originales del XML
Si solo se ve rojo, el .txt coincide con el XML. Una caja solo verde es una que el
preprocesamiento descartó (clase que no usamos o caja menor a MIN_BOX).

Uso:
    python src/preview.py --input C:/Users/ferna/Downloads/RDD2022_CRDDC2022/RDD2022
"""
import argparse
import random
from math import ceil
from pathlib import Path

from PIL import Image, ImageDraw

from preprocessing import CLASSES, read_labels

TILE_W, TILE_H, CAPTION, COLS, HEADER = 480, 380, 16, 4, 28


def read_txt(path, w, h):
    """Etiquetas YOLO -> [(clase, x1, y1, x2, y2)] en píxeles."""
    boxes = []
    for line in path.read_text().splitlines():
        c, cx, cy, bw, bh = line.split()
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        boxes.append((CLASSES[int(c)], cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return boxes


def pick(labels_dir, n, rng):
    """n // 4 etiquetas de cada clase, para que D40 (la menos frecuente) también aparezca."""
    by_class = {c: [] for c in range(len(CLASSES))}
    for f in sorted(labels_dir.glob("*.txt")):
        for c in {int(line.split()[0]) for line in f.read_text().splitlines()}:
            by_class[c].append(f)
    chosen = []
    for c in by_class:
        chosen += rng.sample([f for f in by_class[c] if f not in chosen], n // len(CLASSES))
    return chosen


def draw_tile(image_path, label_path, xml_path):
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    xml_boxes = read_labels(xml_path)[2]
    txt_boxes = read_txt(label_path, w, h)
    img.thumbnail((TILE_W, TILE_H))
    k = img.width / w  # factor de reducción
    d = ImageDraw.Draw(img)
    for name, x1, y1, x2, y2 in xml_boxes:
        if name in CLASSES:
            d.rectangle([x1 * k, y1 * k, x2 * k, y2 * k], outline="lime", width=1)
    for name, x1, y1, x2, y2 in txt_boxes:
        d.rectangle([x1 * k, y1 * k, x2 * k, y2 * k], outline="red", width=2)
        d.text((x1 * k + 2, max(0, y1 * k - 11)), name, fill="red")
    tile = Image.new("RGB", (TILE_W, TILE_H + CAPTION), "white")
    tile.paste(img, (0, CAPTION))
    ImageDraw.Draw(tile).text((2, 2), image_path.name, fill="black")
    return tile


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True, help="carpeta RDD2022 descomprimida (XML originales)")
    p.add_argument("--data", type=Path, default=Path("data/rdd2022"), help="dataset generado")
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--n", type=int, default=20, help="imágenes (múltiplo de 4)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/preview.jpg"))
    a = p.parse_args()

    split = a.data / a.split
    tiles = []
    for label in pick(split / "labels", a.n, random.Random(a.seed)):
        country = label.stem.rsplit("_", 1)[0]
        xml = a.input / country / "train" / "annotations" / "xmls" / f"{label.stem}.xml"
        tiles.append(draw_tile(split / "images" / f"{label.stem}.jpg", label, xml))

    rows = ceil(len(tiles) / COLS)
    sheet = Image.new("RGB", (COLS * TILE_W, HEADER + rows * (TILE_H + CAPTION)), "white")
    ImageDraw.Draw(sheet).text(
        (6, 8), "ROJO = etiquetas .txt (lo que entrena)   VERDE = cajas del XML original   "
                "solo rojo = coinciden", fill="black")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % COLS) * TILE_W, HEADER + (i // COLS) * (TILE_H + CAPTION)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out, quality=85)
    print(f"{len(tiles)} imágenes del split {a.split} -> {a.out}")


if __name__ == "__main__":
    main()
