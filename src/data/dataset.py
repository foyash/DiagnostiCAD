"""PyTorch Dataset over the cached synthetic samples.

Layout is shared across the whole dataset — we don't clone it into every sample
tensor. The training loop broadcasts the layout to the batch dimension.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .. import config


@dataclass
class SharedContext:
    """Everything that's constant across the dataset."""
    layout_img: torch.Tensor    # (LAYOUT_LAYERS, H, W)
    activation: np.ndarray      # (P, n_cells)
    cell_xy: np.ndarray         # (n_cells, 2)
    cell_types: np.ndarray      # (n_cells,) str


class DiagnosticDataset(Dataset):
    def __init__(self, npz_path: Path | None = None, indices: np.ndarray | None = None):
        path = npz_path or (config.DATA_DIR / "synth.npz")
        data = np.load(path, allow_pickle=True)
        self.tester_logs = data["tester_logs"]
        self.heatmaps = data["heatmaps"]
        self.defect_xy = data["defect_xy"]
        self.defect_type = data["defect_type"]
        self.defect_mag = data["defect_mag"]
        self.shared = SharedContext(
            layout_img=torch.from_numpy(data["layout_img"]),
            activation=data["activation"],
            cell_xy=data["cell_xy"],
            cell_types=data["cell_types"],
        )
        self.indices = indices if indices is not None else np.arange(len(self.tester_logs))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        return {
            "tester": torch.from_numpy(self.tester_logs[j]),   # (P, F)
            "heatmap": torch.from_numpy(self.heatmaps[j]),      # (H, W)
            "defect_xy": torch.from_numpy(self.defect_xy[j]),   # (2,)
            "defect_type": torch.tensor(int(self.defect_type[j]), dtype=torch.long),
            "defect_mag": torch.tensor(float(self.defect_mag[j]), dtype=torch.float32),
        }


def train_val_split(dataset: DiagnosticDataset, train_frac: float = config.TRAIN_SPLIT, seed: int = config.RANDOM_SEED):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(dataset.tester_logs))
    cut = int(len(idx) * train_frac)
    train = DiagnosticDataset.__new__(DiagnosticDataset)
    val = DiagnosticDataset.__new__(DiagnosticDataset)
    for attr in ("tester_logs", "heatmaps", "defect_xy", "defect_type", "defect_mag", "shared"):
        setattr(train, attr, getattr(dataset, attr))
        setattr(val, attr, getattr(dataset, attr))
    train.indices = idx[:cut]
    val.indices = idx[cut:]
    return train, val
