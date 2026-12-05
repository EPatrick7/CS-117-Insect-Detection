"""Settings shared by notebook 03 and its helpers. Paths start at the project root."""

from dataclasses import dataclass, field
from pathlib import Path


# The two published long-run checkpoints and histories ended at epoch 100.
PUBLISHED_CONTROL_EPOCHS = 100


@dataclass(frozen=True)
class ExperimentSettings:
    """Use the same training and scoring settings for all models in a comparison."""

    epochs: int = PUBLISHED_CONTROL_EPOCHS
    recall_patience: int = 0
    batch_size: int = 4
    image_size: int = 640
    seed: int = 0
    confidence: float = 0.25
    nms_iou: float = 0.45
    min_confidence_for_curves: float = 0.001

    stock_weights: Path = Path("models/yolov8s-worldv2.pt")
    photos: Path = Path("data/INSECT12C")
    trained: Path = Path("models/trained")
    results: Path = Path("results/final_insect_training")
    # Ultralytics uses its own workspace for relative runs and dataset paths.
    dataset: Path = field(default_factory=lambda: Path("insect12c.yaml").resolve())
    runs: Path = field(default_factory=lambda: Path("runs/final_insect_training").resolve())

    @property
    def histories(self) -> Path:
        """Published per-epoch measurements for the two original 100-epoch runs."""
        return self.results / "histories"
