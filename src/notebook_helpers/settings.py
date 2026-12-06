"""Settings shared by notebook 03 and its helpers. Paths start at the project root."""

from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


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

    stock_weights: Path = REPO_ROOT / "models/yolov8s-worldv2.pt"
    photos: Path = REPO_ROOT / "data/INSECT12C"
    trained: Path = REPO_ROOT / "models/trained"
    results: Path = REPO_ROOT / "results/final_insect_training"
    # Ultralytics uses its own workspace for relative runs and dataset paths.
    dataset: Path = REPO_ROOT / "insect12c.yaml"
    runs: Path = REPO_ROOT / "runs/final_insect_training"

    @property
    def histories(self) -> Path:
        """Published per-epoch measurements for the two original 100-epoch runs."""
        return self.results / "histories"
