"""Baseline of untrained YOLO-World with the prompt "insect", scored on the test split

usage:
    python src/baseline.py

The grouped dataset configuration and stock weights are included in the checkout.
"""
from pathlib import Path

from ultralytics import YOLOWorld


def main():
    root = Path(__file__).resolve().parents[1]
    model = YOLOWorld(str(root / "models/yolov8s-worldv2.pt"))
    model.set_classes(["insect"])
    metrics = model.val(data=str(root / "insect12c.yaml"), split="test", conf=0.001,
                        single_cls=True, project=str(root / "runs/baseline"))

    box = metrics.box
    print(f"precision   {box.mp:.3f}")
    print(f"recall      {box.mr:.3f}")
    print(f"mAP@0.5     {box.map50:.3f}")
    print(f"mAP@0.5:.95 {box.map:.3f}")


if __name__ == "__main__":
    main()
