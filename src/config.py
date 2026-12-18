import torch
from pathlib import Path

# Paths

DATA_DIR = Path("../../../data/data")

TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"

TEST_DIR = Path("data/test")
IMG_PATH = TEST_DIR / "Tomato/IMG_0268.JPG"

MODEL_DIR = Path("models")

LOGS_DIR = Path("logs")
CSV_PATH = LOGS_DIR / "experiments.csv"

# Dataset

IMAGE_SIZE = 224
NUM_CLASSES = 5
BATCH_SIZE = 64

# Training

NUM_EPOCHS = 15
PATIENCE = 3
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-3
DROPOUT = 0.3

# etc

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RANDOM_SEED = 42


CSV_COLUMNS = [
    "run_id",
    "model_name",
    "frozen",
    "augmentation",
    "dropout",
    "seed",
    "lr",
    "weight_decay",
    "batch_size",
    "device",
    "checkpoint_path",
    "history_path",
    "best_epoch",
    "best_val_loss",
    "best_val_acc",
    "best_val_macro_f1",
    "test_acc",
    "test_macro_f1",
]


