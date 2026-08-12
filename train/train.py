"""
Fine-tunes a YOLOv8 model on a PPE (personal protective equipment) dataset.

Before running this:
  1. Get a labeled PPE dataset. Easiest option: search Roboflow Universe for
     a public "Construction Site Safety" dataset -- several exist with
     Hardhat / Safety Vest / NO-Hardhat / NO-Safety Vest classes already
     labeled. Export it in "YOLOv8" format; Roboflow gives you a ready-to-use
     data.yaml plus train/valid/test image+label folders in a zip.
  2. Unzip that export into data/ (e.g. data/construction-safety/).
  3. Point --data at the data.yaml Roboflow gave you, or adapt
     train/dataset.yaml to match your folder layout / class names and use
     that instead.

Training on CPU works but is slow. For anything beyond a quick smoke test,
run this in Google Colab (free GPU) and copy the resulting best.pt back into
models/.

Usage:
    python train/train.py --data data/construction-safety/data.yaml --epochs 50
"""

import argparse

import torch
from ultralytics import YOLO


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"  # Apple Silicon GPU
    if torch.cuda.is_available():
        return "0"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", default="train/dataset.yaml",
        help="Path to the dataset's data.yaml",
    )
    parser.add_argument(
        "--base-model", default="yolov8n.pt",
        help="Pretrained weights to fine-tune from (yolov8n = nano, fastest; "
             "yolov8s/m/l/x are larger and more accurate but slower)",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--device", default="auto",
        help="'auto' picks mps (Apple Silicon) or cuda if available, else cpu. "
             "Or force one explicitly: 'mps', 'cpu', '0' (first CUDA GPU).",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"Training on device: {device}")

    model = YOLO(args.base_model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        name="ppe_finetune",
    )

    print("\nTraining complete.")
    print("Best weights saved to runs/detect/ppe_finetune/weights/best.pt")
    print("Copy that file to models/best.pt, then set model.weights_path in "
          "config.yaml to 'models/best.pt' to use it in src/main.py.")


if __name__ == "__main__":
    main()
