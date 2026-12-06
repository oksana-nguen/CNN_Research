from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR / "data"
WEIGHTS_DIR = BASE_DIR / "weights"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"
SEED = 42
BATCH_SIZE = 128
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
