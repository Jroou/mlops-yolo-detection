"""Automated YOLO training for the Construction-PPE-small dataset (Lab 03)."""

from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
import json
import platform
import sys

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = ArgumentParser(
        description="Automated YOLO training for Construction-PPE-small dataset"
    )
    parser.add_argument("--model", type=str, default="yolo11n.pt",
                        help="Base YOLO model or path to model weights")
    parser.add_argument("--data", type=str,
                        default="datasets/construction-ppe-small/data.yaml",
                        help="Path to dataset YAML configuration")
    parser.add_argument("--epochs", type=int, default=20,
                        help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Training device: cpu or GPU index, for example 0")
    parser.add_argument("--workers", type=int, default=2,
                        help="Number of dataloader workers")
    parser.add_argument("--project", type=str, default="runs/lab03_script",
                        help="Directory for experiment results (relative paths "
                             "are resolved against the project root)")
    parser.add_argument("--name", type=str, default=None,
                        help="Experiment name. If not specified, a timestamp-based "
                             "name is used")
    parser.add_argument("--patience", type=int, default=10,
                        help="Early stopping patience")
    return parser.parse_args()


def resolve_path(path: str) -> Path:
    """Resolve a path against the project root unless it is already absolute."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def create_experiment_name(model_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_model_name = Path(model_name).stem
    return f"{clean_model_name}_construction_ppe_{timestamp}"


def save_run_metadata(run_dir: Path, args, started_at: datetime) -> None:
    finished_at = datetime.now()
    metadata = {
        "created_at": started_at.isoformat(timespec="seconds"),
        "finished_at": finished_at.isoformat(timespec="seconds"),
        "duration_seconds": round((finished_at - started_at).total_seconds(), 1),
        "python_version": sys.version,
        "platform": platform.platform(),
        "model": args.model,
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "project": args.project,
        "name": args.name,
        "patience": args.patience,
        "run_dir": str(run_dir),
        "best_model_path": str(run_dir / "weights" / "best.pt"),
        "last_model_path": str(run_dir / "weights" / "last.pt"),
    }
    output_path = run_dir / "run_metadata.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)


def remove_label_caches(data_path: Path) -> None:
    """YOLO writes *.cache next to the labels; remove them to keep DVC data clean."""
    for cache in data_path.parent.rglob("*.cache"):
        cache.unlink()
        print(f"Removed temporary file: {cache}")


def main():
    args = parse_args()

    data_path = resolve_path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML file not found: {data_path}")

    if args.name is None:
        args.name = create_experiment_name(args.model)

    project_dir = resolve_path(args.project)

    print("Starting YOLO training")
    print(f"Model: {args.model}")
    print(f"Dataset: {data_path}")
    print(f"Epochs: {args.epochs}")
    print(f"Image size: {args.imgsz}")
    print(f"Batch size: {args.batch}")
    print(f"Device: {args.device}")
    print(f"Project: {project_dir}")
    print(f"Experiment name: {args.name}")

    started_at = datetime.now()
    model = YOLO(args.model)

    try:
        model.train(
            data=str(data_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=str(project_dir),
            name=args.name,
            patience=args.patience,
        )
    finally:
        remove_label_caches(data_path)

    run_dir = Path(model.trainer.save_dir)
    save_run_metadata(run_dir, args, started_at)

    print()
    print("Training completed")
    print(f"Results saved to: {run_dir}")
    print(f"Best model: {run_dir / 'weights' / 'best.pt'}")
    print(f"Last model: {run_dir / 'weights' / 'last.pt'}")


if __name__ == "__main__":
    main()
