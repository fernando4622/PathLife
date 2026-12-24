"""Convierte RDD2022 (XML Pascal VOC) a formato YOLO y lo divide en train/val/test.

Entrada: la carpeta de RDD2022 ya descomprimida, con una carpeta por país que contiene
train/images y train/annotations/xmls. Las carpetas test de RDD2022 no traen etiquetas,
así que las imágenes etiquetadas de train se dividen aquí en train/val/test.

Uso:
    python src/preprocessing.py --input C:/Users/ferna/Downloads/RDD2022_CRDDC2022/RDD2022
"""
import argparse
import json
import os
import random
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

CLASSES = ["D00", "D10", "D20", "D40"]
# China_Drone es vista aérea: otro dominio distinto al de las cámaras a nivel de calle.
COUNTRIES = ["China_MotorBike", "Czech", "India", "Japan", "Norway", "United_States"]
MIN_BOX = 10  # píxeles; las cajas más pequeñas se descartan


def read_labels(xml_path):
    """Devuelve (ancho, alto, [(clase, xmin, ymin, xmax, ymax), ...]) de un XML VOC."""
    root = ET.parse(xml_path).getroot()
    w, h = int(root.findtext("size/width")), int(root.findtext("size/height"))
    boxes = []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        coords = [float(bb.findtext(t)) for t in ("xmin", "ymin", "xmax", "ymax")]
        boxes.append((obj.findtext("name").strip(), *coords))
    return w, h, boxes


def to_yolo(w, h, boxes):
    """Líneas YOLO ('clase cx cy ancho alto', normalizados) solo de las 4 clases que usamos."""
    lines = []
    for name, x1, y1, x2, y2 in boxes:
        if name not in CLASSES:
            continue
        x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))  # recorta lo que se sale de la imagen
        y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
        bw, bh = x2 - x1, y2 - y1
        if bw < MIN_BOX or bh < MIN_BOX:
            continue
        lines.append(f"{CLASSES.index(name)} {(x1 + bw / 2) / w:.6f} {(y1 + bh / 2) / h:.6f} "
                     f"{bw / w:.6f} {bh / h:.6f}")
    return lines


def find_xmls(rdd_dir, countries):
    """{país: [rutas de sus XML]}"""
    return {c: sorted((Path(rdd_dir) / c / "train" / "annotations" / "xmls").glob("*.xml"))
            for c in countries}


def make_sample(country, xml):
    """(país, imagen, líneas YOLO), o None si la imagen se omite. Sin líneas = sin daño (fondo)."""
    w, h, boxes = read_labels(xml)
    lines = to_yolo(w, h, boxes)
    if boxes and not lines:
        # Tiene objetos, pero ninguno de nuestras clases (u otras muy pequeñas):
        # no se sabe si está limpia, así que no sirve como fondo.
        return None
    return country, xml.parents[2] / "images" / f"{xml.stem}.jpg", lines


def load_samples(rdd_dir, countries):
    """Todas las muestras y cuántas se omitieron (versión sin mensajes, para las pruebas)."""
    pairs = [(c, x) for c, xmls in find_xmls(rdd_dir, countries).items() for x in xmls]
    samples = [make_sample(c, x) for c, x in pairs]
    return [s for s in samples if s], samples.count(None)


def stratum(country, lines):
    """Grupo para estratificar: país + clase dominante de la imagen (o fondo)."""
    if not lines:
        return f"{country}|fondo"
    counts = Counter(CLASSES[int(line.split()[0])] for line in lines)
    return f"{country}|{max(sorted(counts), key=counts.get)}"  # empate: la clase de menor id


def split_samples(samples, val, test, seed):
    """Split con semilla, estratificado por país y clase dominante."""
    groups = defaultdict(list)
    for s in samples:
        groups[stratum(s[0], s[2])].append(s)
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda s: s[1].name)
        rng.shuffle(items)
        n_test, n_val = round(len(items) * test), round(len(items) * val)
        out["test"] += items[:n_test]
        out["val"] += items[n_test:n_test + n_val]
        out["train"] += items[n_test + n_val:]
    return out


def write_dataset(splits, out):
    """Escribe imágenes (enlaces duros) y etiquetas; devuelve las estadísticas por split."""
    out = Path(out)
    stats = {}
    for name, items in splits.items():
        (out / name / "images").mkdir(parents=True)
        (out / name / "labels").mkdir(parents=True)
        instances = Counter()
        for _, image, lines in items:
            # Enlace duro: no duplica los archivos en disco (debe ser el mismo disco que --input).
            os.link(image, out / name / "images" / image.name)
            (out / name / "labels" / f"{image.stem}.txt").write_text("".join(f"{l}\n" for l in lines))
            instances.update(CLASSES[int(l.split()[0])] for l in lines)
        stats[name] = {
            "images": len(items),
            "background": sum(1 for s in items if not s[2]),
            "instances": {c: instances[c] for c in CLASSES},
        }
    yaml = ["path: " + out.resolve().as_posix(), "train: train/images", "val: val/images",
            "test: test/images", "names:"] + [f"  {i}: {c}" for i, c in enumerate(CLASSES)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")
    return stats


# ------------------------------------------------------------------ mensajes en pantalla
def paso(n, total, titulo):
    print(f"\n── PASO {n}/{total}  {titulo} ".ljust(72, "─"))


def distribucion(titulo, instances, n_images):
    total = sum(instances.values())
    print(f"\n{'─' * 44}\n{titulo}\n{'─' * 44}")
    for c, n in instances.items():
        pct = 100 * n / total
        print(f"{c}  {n:6d} anotaciones  ({pct:5.1f}%)  {'█' * int(pct / 2)}")
    print(f"Total: {total} anotaciones en {n_images} imágenes")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # para que los ─ y █ no fallen al redirigir la salida
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True, help="carpeta RDD2022 descomprimida")
    p.add_argument("--out", type=Path, default=Path("data/rdd2022"), help="carpeta de salida")
    p.add_argument("--val", type=float, default=0.1)
    p.add_argument("--test", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    if a.out.exists() and any(a.out.iterdir()):
        sys.exit(f"{a.out} ya existe y no está vacía: bórrala o usa otro --out")

    print("=" * 60)
    print("RDD2022 PREPROCESAMIENTO: VOC -> YOLO + SPLIT")
    print("=" * 60)

    paso(1, 3, "Escaneando estructura RDD2022")
    xmls = find_xmls(a.input, COUNTRIES)
    for country, files in xmls.items():
        print(f"   {country:<18}: {len(files):5d} pares imagen+XML")
    pairs = [(c, x) for c, files in xmls.items() for x in files]
    print(f"\n   Total pares válidos: {len(pairs)}")

    paso(2, 3, "Convirtiendo Pascal VOC XML -> YOLO TXT")
    samples, omitted = [], []
    for country, xml in tqdm(pairs, desc="   Convirtiendo", ncols=90):
        s = make_sample(country, xml)
        if s:
            samples.append(s)
        else:
            omitted.append(xml.stem)
    con_dano = [s for s in samples if s[2]]
    print(f"\n   Convertidas: {len(con_dano)}  |  Sin daño (fondo): {len(samples) - len(con_dano)}"
          f"  |  Omitidas: {len(omitted)}")
    antes = Counter(CLASSES[int(l.split()[0])] for s in con_dano for l in s[2])
    distribucion("Distribución ANTES del split", {c: antes[c] for c in CLASSES}, len(con_dano))

    pct = f"{round(100 * (1 - a.val - a.test))} / {round(100 * a.val)} / {round(100 * a.test)}"
    paso(3, 3, f"Split estratificado {pct}")
    splits = split_samples(samples, a.val, a.test, a.seed)
    stats = write_dataset(splits, a.out)
    for name, s in stats.items():
        print(f"   {name:<5}: {s['images']} imágenes ({s['background']} sin daño)")
    for name, s in stats.items():
        distribucion(f"Distribución en {name.upper()}", s["instances"], s["images"] - s["background"])

    (a.out / "skipped_images.txt").write_text("".join(f"{n}\n" for n in omitted))
    info = {"seed": a.seed, "countries": COUNTRIES, "omitidas": len(omitted), "splits": stats}
    (a.out / "stats.json").write_text(json.dumps(info, indent=2))
    print(f"\n   Omitidas guardadas en: {a.out / 'skipped_images.txt'}")
    print(f"   Dataset listo: {a.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
