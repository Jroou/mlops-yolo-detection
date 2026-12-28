"""Run prediction with a trained YOLO model (Lab 03)."""

from argparse import ArgumentParser
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = ArgumentParser(description="Run prediction using a trained YOLO model")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to trained YOLO model")
    parser.add_argument("--source", type=str,
                        default="datasets/construction-ppe-small/images/test",
                        help="Path to image, directory, or video")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold")
    parser.add_argument("--project", type=str, default="runs/lab03_prediction",
                        help="Directory for prediction results (relative paths "
                             "are resolved against the project root)")
    parser.add_argument("--name", type=str, default="predictions_best_model",
                        help="Prediction run name")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Inference device: cpu or GPU index")
    return parser.parse_args()


def resolve_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def main():
    args = parse_args()

    model_path = resolve_path(args.model)
    source_path = resolve_path(args.source)
    project_dir = resolve_path(args.project)

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    if not source_path.exists():
        raise FileNotFoundError(f"Prediction source not found: {source_path}")

    model = YOLO(str(model_path))

    results = model.predict(
        source=str(source_path),
        conf=args.conf,
        device=args.device,
        project=str(project_dir),
        name=args.name,
        save=True,
    )

    # Real directory chosen by Ultralytics (adds -2, -3 ... if the name exists)
    prediction_dir = Path(results[0].save_dir) if results else project_dir / args.name

    print("Prediction completed")
    print(f"Images processed: {len(results)}")
    print(f"Results saved to: {prediction_dir}")


if __name__ == "__main__":
    main()
