# PathLife: road damage detection

English · [Español](#pathlife-detección-de-daños-en-carreteras)

PathLife detects four types of pavement damage in road photos with a YOLO model trained on
[RDD2022](https://arxiv.org/abs/2209.08538), a multi-country road damage dataset. The goal is
to serve the model through a FastAPI backend and a React frontend.

| Class | Damage |
|---|---|
| D00 | Longitudinal crack |
| D10 | Transverse crack |
| D20 | Alligator crack |
| D40 | Pothole |

## Roadmap

- [x] Data preparation and label check
- [ ] Baseline training on Colab
- [ ] Evaluation and error analysis
- [ ] FastAPI backend
- [ ] React frontend and deployment

## Repository layout

```
src/preprocessing.py   RDD2022 (VOC XML) to YOLO format, seeded train/val/test split
src/preview.py         contact sheet to check the converted labels by eye
src/train.py           resumable training, built for Colab disconnections
src/evaluate.py        test-set metrics and best confidence threshold
src/export_weights.py  strips optimizer state so the weights are small enough to deploy
notebooks/             train_colab.ipynb
tests/                 data pipeline tests and an end-to-end interrupt/resume test
```

## Data

RDD2022 is not redistributed here. Download it from
[figshare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547)
(about 13 GB; it is a zip that contains one zip per country) and unzip it so that every country
has `train/images` and `train/annotations/xmls`. See the dataset page for its terms of use. Then:

```bash
python src/preprocessing.py --input <path to the unzipped RDD2022 folder> --out data/rdd2022
```

The script converts the Pascal VOC XML files to YOLO labels and builds the split. Images are
hard-linked instead of copied, so `--input` and `--out` must be on the same disk.

Decisions:

- The official `test` folders have no labels, so the labelled `train` images are split into
  train, validation and test (80/10/10). The split is seeded and stratified by country and
  dominant class.
- `China_Drone` is excluded: it is aerial imagery, a different domain from road-level cameras.
- Only D00, D10, D20 and D40 are used. Images that contain objects but none of those classes
  are skipped instead of being treated as clean background. Boxes smaller than 10 px are dropped.
- Images with no damage are kept as background.

Result with seed 42:

| Split | Images | Without damage | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|---|
| train | 26,853 | 9,375 | 19,606 | 8,400 | 8,279 | 5,101 |
| val | 3,356 | 1,172 | 2,435 | 1,056 | 1,025 | 672 |
| test | 3,356 | 1,172 | 2,487 | 1,050 | 1,019 | 659 |

2,419 images were skipped. Class proportions are nearly identical across the three splits.

### Known biases

- The share of images without damage depends heavily on the country: Norway 64%, Czech Republic
  62%, India 55%, Japan 9%, United States 0%, China (motorbike) 0%. A model could learn the
  country instead of the damage, so metrics should also be reported per country.
- D40 is 12% of the instances, and almost all of them come from India and Japan.
- Frames from the same video look alike and the split is by image, so test scores may be a
  little optimistic compared with a road or country the model has never seen.

### Label check

`src/preview.py` draws the converted labels (red) over the original XML boxes (green) on random
images, five per class. Where only red is visible, both agree.

![Label check](docs/label_preview.jpg)

## Training on Google Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fernando4622/PathLife/blob/main/notebooks/train_colab.ipynb)

Colab sessions have usage limits, so training is built to survive disconnections:

- `last.pt` (weights plus optimizer and scheduler state) is written every epoch to the project
  folder, which the notebook points at Google Drive.
- `--save-period N` also keeps a snapshot every N epochs (`epoch0.pt`, `epoch5.pt`, ...; the
  numbering starts at 0). Each snapshot is about three times the size of the weights because it
  includes the optimizer.
- Running the same command again after a disconnection resumes from `last.pt`. If the run had
  already finished, nothing happens.
- The dataset always lives on Colab's local disk, which is erased at the end of each session. If
  `pathlife_rdd2022.zip` (the output of `preprocessing.py`, zipped) is in `MyDrive/PathLife/`, the
  notebook copies and unzips it; otherwise it downloads RDD2022 from figshare and builds the
  dataset again.

```bash
python src/preprocessing.py --input /content/rdd2022_raw --out /content/data/rdd2022
python src/train.py --data /content/data/rdd2022/data.yaml \
    --project /content/drive/MyDrive/PathLife/runs --epochs 100 --save-period 5
```

Defaults: `yolov8m.pt`, 640 px, batch 16, patience 30. Any Ultralytics detector works through
`--model`.

No augmentation is applied to the dataset on disk. Training uses Ultralytics' default online
augmentation settings (mosaic, horizontal flip, HSV colour jitter, scale and translation),
unchanged.

## Evaluation

```bash
python src/evaluate.py --weights runs/pathlife/weights/best.pt --data data/rdd2022/data.yaml
python src/export_weights.py --src runs/pathlife/weights/best.pt --dst weights/best.pt
```

`evaluate.py` computes mAP the standard way (`conf=0.001`) on the test split and reports
precision, recall and F1 at the confidence threshold that maximises the mean F1. Results will be
added here after the first full training run.

## Tests

```bash
pytest              # conversion, box clipping, split leakage, determinism
pytest -m slow      # train, interrupt, resume, evaluate and export on tiny synthetic data
```

The slow test needs a `yolov8n.pt` file in `tests/`, which is not committed.

## Limitations

- Trained on RDD2022 only (Japan, India, Czech Republic, Norway, United States, China
  motorbike). Expect weaker results on other roads, cameras, night scenes or heavy rain.
- Some annotations are loose: a few boxes cover most of the road width, and some are very small.
- It is a research model, not a certified inspection tool.

## Acknowledgements

Dataset: [RDD2022](https://arxiv.org/abs/2209.08538). Model and training code:
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics).

---

# PathLife: detección de daños en carreteras

[English](#pathlife-road-damage-detection) · Español

PathLife detecta cuatro tipos de daño en el pavimento en fotos de carretera con un modelo YOLO
entrenado con [RDD2022](https://arxiv.org/abs/2209.08538), un dataset multinacional de daños
viales. El objetivo es servir el modelo con un backend en FastAPI y un frontend en React.

| Clase | Daño |
|---|---|
| D00 | Grieta longitudinal |
| D10 | Grieta transversal |
| D20 | Grieta de cocodrilo |
| D40 | Bache |

## Hoja de ruta

- [x] Preparación de datos y revisión de etiquetas
- [ ] Entrenamiento base en Colab
- [ ] Evaluación y análisis de errores
- [ ] Backend en FastAPI
- [ ] Frontend en React y despliegue

## Estructura

```
src/preprocessing.py   RDD2022 (XML VOC) a formato YOLO, split train/val/test con semilla
src/preview.py         hoja de contacto para revisar las etiquetas convertidas
src/train.py           entrenamiento reanudable, pensado para desconexiones de Colab
src/evaluate.py        métricas en test y mejor umbral de confianza
src/export_weights.py  quita el estado del optimizador para que los pesos sean ligeros
notebooks/             train_colab.ipynb
tests/                 pruebas del pipeline y una prueba de interrupción y reanudación
```

## Datos

RDD2022 no se redistribuye aquí. Se descarga de
[figshare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547)
(unos 13 GB; es un zip que contiene un zip por país) y se descomprime para que cada país tenga
`train/images` y `train/annotations/xmls`. Los términos de uso están en la página del dataset.
Después:

```bash
python src/preprocessing.py --input <ruta a la carpeta RDD2022 descomprimida> --out data/rdd2022
```

El script convierte los XML Pascal VOC a etiquetas YOLO y crea el split. Las imágenes se enlazan
(enlace duro) en lugar de copiarse, así que `--input` y `--out` deben estar en el mismo disco.

Decisiones:

- Las carpetas `test` oficiales no traen etiquetas, así que las imágenes etiquetadas de `train`
  se dividen en train, validación y test (80/10/10). El split usa semilla y está estratificado
  por país y clase dominante.
- `China_Drone` se excluye: son imágenes aéreas, un dominio distinto al de cámaras a nivel de calle.
- Solo se usan D00, D10, D20 y D40. Las imágenes que tienen objetos pero ninguna de esas clases
  se omiten en lugar de tratarse como fondo limpio. Las cajas menores a 10 px se descartan.
- Las imágenes sin daño se conservan como fondo.

Resultado con semilla 42:

| Split | Imágenes | Sin daño | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|---|
| train | 26,853 | 9,375 | 19,606 | 8,400 | 8,279 | 5,101 |
| val | 3,356 | 1,172 | 2,435 | 1,056 | 1,025 | 672 |
| test | 3,356 | 1,172 | 2,487 | 1,050 | 1,019 | 659 |

Se omitieron 2,419 imágenes. Las proporciones de clases son casi iguales en los tres conjuntos.

### Sesgos conocidos

- El porcentaje de imágenes sin daño depende mucho del país: Noruega 64%, Chequia 62%, India 55%,
  Japón 9%, Estados Unidos 0%, China (moto) 0%. Un modelo podría aprender el país en lugar del
  daño, por lo que conviene reportar las métricas también por país.
- D40 es el 12% de las instancias, y casi todas vienen de India y Japón.
- Los fotogramas de un mismo video se parecen y el split es por imagen, por lo que las métricas
  de test pueden ser algo optimistas frente a una carretera o un país que el modelo no ha visto.

### Revisión de etiquetas

`src/preview.py` dibuja las etiquetas convertidas (rojo) sobre las cajas originales del XML
(verde) en imágenes al azar, cinco por clase. Donde solo se ve rojo, ambas coinciden.

![Revisión de etiquetas](docs/label_preview.jpg)

## Entrenamiento en Google Colab

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fernando4622/PathLife/blob/main/notebooks/train_colab.ipynb)

Colab tiene límites de uso, así que el entrenamiento está hecho para sobrevivir a las
desconexiones:

- `last.pt` (pesos más estado del optimizador y del scheduler) se escribe en cada época en la
  carpeta del proyecto, que el notebook apunta a Google Drive.
- `--save-period N` guarda además una copia cada N épocas (`epoch0.pt`, `epoch5.pt`, ...; la
  numeración empieza en 0). Cada copia pesa unas tres veces los pesos porque incluye el optimizador.
- Al ejecutar el mismo comando después de una desconexión, continúa desde `last.pt`. Si la
  corrida ya había terminado, no hace nada.
- El dataset siempre vive en el disco local de Colab, que se borra al terminar cada sesión. Si
  `pathlife_rdd2022.zip` (el resultado de `preprocessing.py`, comprimido) está en
  `MyDrive/PathLife/`, el notebook lo copia y lo descomprime; si no, descarga RDD2022 de figshare
  y construye el dataset de nuevo.

```bash
python src/preprocessing.py --input /content/rdd2022_raw --out /content/data/rdd2022
python src/train.py --data /content/data/rdd2022/data.yaml \
    --project /content/drive/MyDrive/PathLife/runs --epochs 100 --save-period 5
```

Valores por defecto: `yolov8m.pt`, 640 px, batch 16, paciencia 30. Con `--model` sirve cualquier
detector de Ultralytics.

No se aplica augmentation al dataset en disco. El entrenamiento usa el augmentation online por
defecto de Ultralytics (mosaic, volteo horizontal, variación de color HSV, escala y traslación),
sin cambios.

## Evaluación

```bash
python src/evaluate.py --weights runs/pathlife/weights/best.pt --data data/rdd2022/data.yaml
python src/export_weights.py --src runs/pathlife/weights/best.pt --dst weights/best.pt
```

`evaluate.py` calcula el mAP de forma estándar (`conf=0.001`) sobre el split de test y reporta
precisión, recall y F1 en el umbral de confianza que maximiza el F1 medio. Los resultados se
añadirán aquí después del primer entrenamiento completo.

## Pruebas

```bash
pytest              # conversión, recorte de cajas, fuga entre splits, determinismo
pytest -m slow      # entrenar, interrumpir, reanudar, evaluar y exportar con datos sintéticos
```

La prueba lenta necesita un archivo `yolov8n.pt` en `tests/`, que no se sube al repositorio.

## Limitaciones

- Entrenado solo con RDD2022 (Japón, India, Chequia, Noruega, Estados Unidos, China en moto).
  Se esperan peores resultados en otras carreteras, cámaras, escenas nocturnas o lluvia fuerte.
- Algunas anotaciones son imprecisas: unas cajas cubren casi todo el ancho de la calle y otras
  son muy pequeñas.
- Es un modelo de investigación, no una herramienta de inspección certificada.

## Agradecimientos

Dataset: [RDD2022](https://arxiv.org/abs/2209.08538). Modelo y código de entrenamiento:
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics).
