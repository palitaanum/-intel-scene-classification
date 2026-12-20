"""Central configuration: paths, class names and default hyper-parameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TRAIN_DIR = DATA_DIR / "seg_train" / "seg_train"
TEST_DIR = DATA_DIR / "seg_test" / "seg_test"
PRED_DIR = DATA_DIR / "seg_pred" / "seg_pred"  # unlabeled images, not used for training

SPLITS_DIR = ROOT / "splits"
CKPT_DIR = ROOT / "checkpoints"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
NUM_CLASSES = len(CLASSES)

SEED = 42
VAL_FRACTION = 0.15
IMG_SIZE = 150

# ImageNet statistics (used for pretrained backbones)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
