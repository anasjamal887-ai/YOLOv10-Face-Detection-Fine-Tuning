import argparse
import json
from pathlib import Path

from ultralytics import YOLOv10


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained face detector.")
    parser.add_argument("--data", type=Path, default=ROOT / "data.yaml")
    parser.add_argument("--weights", type=Path, default=ROOT / "runs/train/exp16/weights/best.pt")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", type=Path, default=ROOT / "runs/reproduction/eval")
    args = parser.parse_args()

    for path in (args.data, args.weights):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    model = YOLOv10(str(args.weights.resolve()))
    metrics = model.val(
        data=str(args.data.resolve()),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.project.resolve()),
        name=args.split,
    )
    result = {
        "split": args.split,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
    }
    report = Path(metrics.save_dir) / "metrics.json"
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Metrics saved to {report}")


if __name__ == "__main__":
    main()
