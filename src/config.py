"""Central configuration.

Kept small; hyperparameters live at the module they belong to unless a downstream
module also needs them, in which case they land here.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_cache"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"
for _d in (DATA_DIR, MODELS_DIR, ARTIFACTS_DIR):
    _d.mkdir(exist_ok=True)

RANDOM_SEED = 42

# Layout geometry.
GRID_CELLS = 16              # cells per side, so 16x16 = 256 standard cells
LAYOUT_RES = 64              # rasterized image side length
LAYOUT_LAYERS = 4            # channel per mask layer we care about
CELL_TYPES = ("INV", "NAND", "NOR", "XOR", "FF")

# Tester patterns.
N_TEST_PATTERNS = 32
FEATURES_PER_PATTERN = 4     # (mean_delay, max_delay, current, noise_margin)

# Defect types.
DEFECT_TYPES = ("OPEN", "SHORT", "RESISTIVE", "BRIDGE")
DEFECT_RADIUS_CELLS = 1.5    # how many cells' worth of neighborhood a defect perturbs

# Dataset generation.
DATASET_SIZE = 2000
TRAIN_SPLIT = 0.85
