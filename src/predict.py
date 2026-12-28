from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

model = YOLO("yolo11n.pt")

results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    conf=0.25,
    save=True,
    project=str(ROOT / "runs"),
    name="smoke_predict"
)

print("Smoke test completed.")
print(f"Number of result objects: {len(results)}")
