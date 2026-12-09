import argparse
from pathlib import Path

from ultralytics import YOLOv10


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv10n for face detection.")
    parser.add_argument("--data", type=Path, default=ROOT / "data.yaml")
    parser.add_argument("--weights", type=Path, default=ROOT / "pretrain_weights/yolov10n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", type=Path, default=ROOT / "runs/reproduction/train")
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(f"Dataset configuration not found: {args.data}")
    if not args.weights.is_file():
        parser.error(f"Pretrained YOLOv10n weights not found: {args.weights}. See README.md.")

    model = YOLOv10(str(ROOT / "ultralytics/cfg/models/v10/yolov10n.yaml"))
    model.load(str(args.weights.resolve()))
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        cache=False,
        seed=0,
        project=str(args.project.resolve()),
        name="yolov10n-face",
    )


if __name__ == "__main__":
    main()
