# Construction Site PPE Detection System

A CS degree project: a Python system that watches construction-site video
(webcam or file), uses an object-detection model to spot workers missing
required safety gear (hard hat, safety vest), and automatically emails the
employer a short video clip as evidence when a violation occurs.

## How it works, in plain terms

1. **Object detection** (`src/detector.py`): every video frame is passed
   through a **YOLOv8** model. YOLO ("You Only Look Once") is a neural
   network that looks at an image once and outputs a list of bounding boxes,
   each with a class label ("Hardhat", "NO-Hardhat", ...) and a confidence
   score. We use a version pretrained on millions of general images (COCO),
   then **fine-tune** it on a small PPE-specific dataset — this is called
   *transfer learning*: instead of learning to see from scratch, the model
   reuses what it already knows about edges/shapes/objects and just learns
   to recognize a few new categories.

2. **Violation logic** (`src/ppe_rules.py`): pure Python, no ML involved.
   The PPE dataset we recommend already labels the *absence* of gear
   directly (`NO-Hardhat`, `NO-Safety Vest`), so "is this a violation?" is
   just "is this detected class name in the violation list from
   `config.yaml`?". Kept as plain functions/dataclasses on purpose, so it's
   trivially unit-testable (`tests/test_ppe_rules.py`) without a GPU, model,
   or camera.

3. **Evidence clip** (`src/video_buffer.py`, `src/clip_writer.py`): the
   system keeps a rolling buffer of the last few seconds of video at all
   times (a `collections.deque`). When a violation fires, it keeps that
   "pre-roll" and records a couple more seconds of "post-roll", then writes
   the whole thing out as an `.mp4` — so the evidence shows what led up to
   the violation, not just one frame.

4. **Alerting** (`src/alert_manager.py`, `src/emailer.py`): once a clip is
   written, it's emailed to the employer via Gmail SMTP with the violation
   type and timestamp in the body. A per-violation-type cooldown (default 5
   minutes, see `config.yaml`) stops an ongoing violation from spamming a
   new email every single frame.

5. **`src/main.py`** ties it together: reads frames from a webcam or video
   file, runs steps 1–4 per frame, and shows a live window with green boxes
   (compliant) / red boxes (violation) so you can demo it.

## Project layout

```
construction project/
├── config.yaml          # all tunable settings (thresholds, cooldown, classes, ...)
├── .env.example          # copy to .env and fill in your email credentials
├── requirements.txt
├── src/                  # the actual application
├── train/                # scripts to fine-tune YOLOv8 on a PPE dataset
├── models/                # trained weights go here (not committed to git)
├── data/                  # your downloaded/labeled dataset goes here
└── tests/                 # unit tests (pytest)
```

## Setup

```bash
cd "construction project"
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then edit .env with real values
```

### Email setup (Gmail app password)

1. Enable 2-Step Verification on the Gmail account that will send alerts.
2. Generate an app password: https://myaccount.google.com/apppasswords
3. Put that Gmail address + app password + the employer's email into `.env`.

If `.env` isn't filled in, the app still runs and prints detections/logs —
it just skips sending email (see the warning it prints on startup).

## Running it

```bash
# Quick pipeline smoke test using the stock COCO model (only knows "Person",
# not PPE specifically -- good for checking wiring before you've trained):
python -m src.main --source 0            # webcam
python -m src.main --source path/to.mp4  # video file

# Headless (no display window), e.g. for a server:
python -m src.main --source path/to.mp4 --no-display
```

Press `q` in the video window to quit.

## Training a real PPE model

The stock model only knows generic COCO classes (person, car, dog, ...) —
it has no idea what a hard hat is. To actually detect PPE:

1. Get a labeled dataset. Search **Roboflow Universe** for a public
   "Construction Site Safety" dataset — several already have `Hardhat`,
   `NO-Hardhat`, `Safety Vest`, `NO-Safety Vest` classes labeled and ready to
   export. Export in **YOLOv8** format (gives you a zip with a `data.yaml`
   and `train/valid/test` image+label folders).
2. Unzip it into `data/` (e.g. `data/construction-safety/`).
3. Fine-tune:
   ```bash
   python train/train.py --data data/construction-safety/data.yaml --epochs 50
   ```
   `--device` defaults to `auto` (picks Apple Silicon MPS or CUDA if
   available, else CPU). On CPU this can take hours; on an Apple Silicon Mac
   or a CUDA GPU it's much faster (a 50-epoch run on an M4 with MPS took
   about 33 minutes for this dataset). For anything bigger, use **Google
   Colab** (free GPU) — upload the dataset, `pip install ultralytics`, run
   the same training call, then download `best.pt`.
4. Copy the resulting weights (`runs/detect/ppe_finetune/weights/best.pt`)
   to `models/best.pt` and update `config.yaml`:
   ```yaml
   model:
     weights_path: "models/best.pt"
   ```
   Also update `detection.violation_classes` in `config.yaml` to match
   whatever `NO-*` class names your dataset actually uses.

### Current status of this project

Already trained and wired up: [Construction Site Safety](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety)
(717 images, CC BY 4.0) fine-tuned from `yolov8n.pt` for 50 epochs on an
Apple M4 (MPS). Results on the held-out validation set:

| Class          | Precision | Recall | mAP50 |
|----------------|-----------|--------|-------|
| NO-Hardhat     | 0.74      | 0.42   | 0.51  |
| NO-Safety Vest | 0.80      | 0.48   | 0.57  |
| NO-Mask        | 0.83      | 0.34   | 0.47  |
| Hardhat        | 0.90      | 0.58   | 0.72  |
| Safety Vest    | 0.82      | 0.46   | 0.70  |
| Person         | 0.90      | 0.65   | 0.78  |

Recall is the weak point (i.e. it misses some real violations more than it
false-alarms) — expected for only 521 training images and 50 epochs on the
smallest YOLOv8 variant. Manually spot-checked against real held-out test
images and it correctly flagged `NO-Mask` and `NO-Safety Vest` violations
worker-by-worker. To improve it: more epochs, a bigger base model
(`yolov8s`/`yolov8m`), more training images, or data augmentation.

## Testing

```bash
pytest tests/ -v
```

The unit tests cover the violation-detection logic only (`ppe_rules.py`) —
deliberately no ML/camera dependency, so they run instantly and
deterministically. End-to-end testing (does a real violation actually
trigger a real email) is manual: run `src/main.py` against a test clip that
contains a person without a hard hat and confirm the `.mp4` shows up in
`clips/` and the email arrives.

## Known limitations / good talking points for your writeup

- **Footwear detection is out of scope.** Public PPE datasets rarely label
  protective footwear, and it's usually out of frame at typical camera
  angles anyway. The system is built generically (`violation_classes` is
  config-driven, not hardcoded), so adding a footwear class is just a matter
  of a dataset that labels it.
- **No person-to-gear association.** With the recommended dataset, "no
  hardhat" is its own detected class, so in a frame with multiple workers
  the system flags *that a violation exists* but doesn't pinpoint *which*
  worker. A documented extension: run a `Person` detector, then use IoU
  (intersection-over-union) between person boxes and gear boxes to attribute
  violations to individuals.
- **Cooldown is per violation-class, not per-person or per-camera-region**,
  for simplicity. A multi-camera or multi-worker deployment would want
  per-track (e.g. via object tracking, not just per-frame detection) alerting.

## Extension ideas

- Add a simple dashboard (Flask/Streamlit) showing violation history.
- Swap the single fixed `EMPLOYER_EMAIL` for a lookup table (site → employer).
- Add object tracking (e.g. ByteTrack, built into Ultralytics) so violations
  are attributed to a specific tracked worker across frames, not just "some
  violation happened this frame."
