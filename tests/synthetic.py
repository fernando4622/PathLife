"""Crea un RDD2022 falso y diminuto, con la misma estructura de carpetas que el real."""
import random
from pathlib import Path

from PIL import Image


def _xml(w, h, objects):
    objs = "".join(
        f"<object><name>{n}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin>"
        f"<xmax>{c}</xmax><ymax>{d}</ymax></bndbox></object>"
        for n, a, b, c, d in objects
    )
    return f"<annotation><size><width>{w}</width><height>{h}</height></size>{objs}</annotation>"


def make_raw(root: Path, countries=("Czech", "Japan"), per_country=40, size=(96, 64), seed=0) -> Path:
    """<root>/<país>/train/{images, annotations/xmls}, con casos normales y casos límite."""
    rng = random.Random(seed)
    w, h = size
    for country in countries:
        images = root / country / "train" / "images"
        xmls = root / country / "train" / "annotations" / "xmls"
        images.mkdir(parents=True)
        xmls.mkdir(parents=True)
        for i in range(per_country):
            stem = f"{country}_{i:06d}"
            Image.new("RGB", size, (rng.randrange(256),) * 3).save(images / f"{stem}.jpg")
            kind = i % 5
            if kind == 0:      # sin daño: fondo
                objs = []
            elif kind == 1:    # solo una clase que no usamos: se omite
                objs = [("D43", 5, 5, 40, 30)]
            elif kind == 2:    # una caja válida + una diminuta + una clase que no usamos
                objs = [("D00", 10, 10, 50, 40), ("D10", 1, 1, 4, 4), ("D44", 2, 2, 30, 30)]
            elif kind == 3:    # caja que se sale de la imagen: debe recortarse
                objs = [("D20", 0, 0, w + 20, h + 20)]
            else:
                objs = [("D40", 20, 20, 60, 50)]
            (xmls / f"{stem}.xml").write_text(_xml(w, h, objs), encoding="utf-8")
    return root
