"""Defect representation + injection.

A Defect is a location + type + magnitude. The physics module reads these and
applies the corresponding perturbation to the forward-simulated tester log.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import config


@dataclass
class Defect:
    x: float             # cell-grid coordinates [0, GRID_CELLS)
    y: float
    type_idx: int        # index into config.DEFECT_TYPES
    magnitude: float     # [0.3, 1.0] — how strongly it perturbs

    @property
    def type_name(self) -> str:
        return config.DEFECT_TYPES[self.type_idx]


def random_defect(rng: np.random.Generator) -> Defect:
    return Defect(
        x=float(rng.uniform(0.5, config.GRID_CELLS - 0.5)),
        y=float(rng.uniform(0.5, config.GRID_CELLS - 0.5)),
        type_idx=int(rng.integers(0, len(config.DEFECT_TYPES))),
        magnitude=float(rng.uniform(0.4, 1.0)),
    )


def affected_cells(defect: Defect, cell_xy: np.ndarray) -> np.ndarray:
    """Return a per-cell weight in [0, 1] for how strongly the defect touches it.

    Gaussian falloff over Euclidean distance in cell-grid units; a defect
    directly on a cell gets weight ~1, a defect further than ~2 cells away
    gets negligible weight. This is the geometric coupling that the model
    ultimately has to *invert*.
    """
    d = np.linalg.norm(cell_xy - np.array([defect.x, defect.y]), axis=1)
    sigma = config.DEFECT_RADIUS_CELLS
    return np.exp(-(d ** 2) / (2 * sigma ** 2)).astype(np.float32)


def heatmap_target(defect: Defect) -> np.ndarray:
    """Ground-truth heatmap the localization head is trained against.

    A 2-D Gaussian on the rasterized layout coordinate frame centered on the
    defect. Shape: (LAYOUT_RES, LAYOUT_RES).
    """
    H = W = config.LAYOUT_RES
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    scale = W / config.GRID_CELLS
    cx, cy = defect.x * scale, defect.y * scale
    sigma_px = config.DEFECT_RADIUS_CELLS * scale
    heat = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma_px ** 2))
    return heat.astype(np.float32)
