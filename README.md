# dicom-image-analysis

A small demo pipeline for DICOM images: read DICOM files, generate
synthetic scans, segment simple shapes with a tiny PyTorch UNet, and
serve the results through a FastAPI service with a plain HTML viewer.

> **This is a demo with synthetic data only. It is not a clinical
> tool, not for diagnosis, and has no clinical validity.** Every image
> in this repo is made up — small grey squares with circles and
> rectangles drawn on them. There is no real patient data here, no real
> scans, and nothing in this repo should be used to make any medical
> decision.

## What it does

- **DICOM ingestion** (`dicom_image_analysis/dicom_io.py`) — read a
  DICOM file with pydicom, pull out the pixel data and basic metadata
  (rows, columns, modality, study description). Patient fields in
  generated files are fixed synthetic placeholders
  (`SYNTHETIC^PATIENT` / `SYNTH-0001`).
- **Synthetic data generator** (`synthetic.py`) — makes small DICOM
  files (64x64 by default) with a noisy background and one or two
  simple shapes. The shapes are the ground-truth mask the model
  learns to find. Seeded, so the same seed always gives the same
  image.
- **Segmentation model** (`model.py`, `train.py`) — a tiny UNet
  (two downsampling levels, base width 8 channels, under 100k
  parameters) trained and evaluated on the synthetic data only, CPU
  only, a handful of steps. It finds circles and rectangles in
  made-up images. That is all it does.
- **Inference service** (`app.py`) — FastAPI. Upload a DICOM file to
  `POST /predict` and get back the predicted mask as a base64 PNG,
  the input image as a base64 PNG, and basic stats (foreground pixel
  count and fraction).
- **Image viewer** (`static/viewer.html`) — a plain HTML/JS page
  served at `/`. Pick a `.dcm` file, press a button, and the scan
  shows on a canvas with the predicted mask as a red overlay. No
  build step.
- **Batch processing** (`batch.py`) — point it at a folder of DICOM
  files and it writes one mask PNG per file plus a `summary.json`
  with counts. A file that fails to read is logged and skipped; the
  rest of the batch still runs.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Generate synthetic DICOMs, train a few steps, evaluate, run a batch
python run_demo.py

# Start the viewer (http://127.0.0.1:8000)
uvicorn dicom_image_analysis.app:app --reload

# Docker
docker build -t dicom-image-analysis .
docker run -p 8000:8000 dicom-image-analysis
```

## Example output

Real output of `python run_demo.py` (8 synthetic 64x64 files, 30
training steps, CPU):

```
Generated 8 synthetic DICOM files in /tmp/dicom_demo_ef956opw/dicoms
TinyUNet parameters: 29,321
Training loss: 1.2233 (step 1) -> 0.0962 (step 30)
Eval on 8 fresh synthetic images: mean IoU = 0.849 (synthetic shapes only — not a clinical accuracy figure)
Batch: 8/8 files processed, 0 failed. Masks + summary.json in /tmp/dicom_demo_ef956opw/masks
```

The IoU above is measured on fresh synthetic images — it says how
well the demo model finds circles and rectangles in made-up images.
It is not a clinical accuracy figure, and this project makes no
diagnostic claims of any kind.

## API reference

| Method & path | Description |
|---|---|
| `GET /` | HTML viewer (upload a DICOM, see the mask overlay) |
| `GET /health` | Liveness |
| `POST /predict` (multipart `file`) | Segment one DICOM file; returns image + mask PNGs (base64) and stats |

## Using the pieces in your own code

```python
from dicom_image_analysis import (
    TinyUNet, generate_dataset, process_folder, read_dicom, train_demo,
)

# Make 8 synthetic DICOM files
paths = generate_dataset("data/dicoms", count=8, size=64)

# Read one back
data = read_dicom(paths[0])
print(data["rows"], data["columns"], data["modality"])

# Train the tiny UNet for a few steps on synthetic data
model = train_demo(steps=5)["model"]

# Segment a whole folder
summary = process_folder("data/dicoms", "data/masks", model=model)
print(summary["processed"], "of", summary["total_files"], "processed")
```

## Tests

```bash
pip install -r requirements.txt
pytest -v
```

17 tests covering synthetic DICOM generation and pydicom read-back
(including the synthetic-placeholder patient fields and rejection of
non-DICOM input), the UNet forward pass and short training run,
evaluation bounds, the FastAPI endpoints (health, viewer page,
`/predict` with a real generated file, rejection of bad uploads),
and batch processing (masks + summary, a broken file not stopping
the batch, empty input).

## Limitations

- **Synthetic data only.** The model has only ever seen circles and
  rectangles on noise. It knows nothing about anatomy and would be
  meaningless on a real scan.
- **Not a clinical tool.** No diagnosis, no triage, no clinical
  validity. Do not use it on real patient data.
- **The model is deliberately tiny.** A few thousand training steps
  on simple shapes is enough for the demo; it is not a serious
  segmentation model and is not presented as one.
- **No persistence.** The API trains its demo model in memory at
  first use and keeps nothing between restarts. Batch output is
  plain files on disk.

## License

MIT — see [LICENSE](LICENSE).
