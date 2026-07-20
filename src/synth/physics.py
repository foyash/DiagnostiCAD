"""Forward physics: (design, defect, test patterns) → tester log.

The physics is deliberately simple but chosen so:
  - Defect *type* is decodable from the shape of the perturbation across
    features (delay vs current vs margin).
  - Defect *location* is decodable only from how the perturbation is
    distributed *across test patterns* — because each pattern activates a
    different subset of cells, and only cells near the defect get perturbed.

That last property is what forces the model to fuse layout + tester log —
neither alone can localize.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .. import config
from .defects import Defect, affected_cells
from .layout import Design


# Per-cell-type nominal (delay, current, margin) fingerprint.
_CELL_FINGERPRINT = {
    "INV":  np.array([0.20, 0.30, 0.80], dtype=np.float32),
    "NAND": np.array([0.30, 0.45, 0.75], dtype=np.float32),
    "NOR":  np.array([0.35, 0.40, 0.70], dtype=np.float32),
    "XOR":  np.array([0.55, 0.60, 0.65], dtype=np.float32),
    "FF":   np.array([0.70, 0.50, 0.60], dtype=np.float32),
}


# Per-defect-type perturbation on (delay, current, margin) — magnitude scales this.
_DEFECT_SIGNATURE = {
    "OPEN":      np.array([+1.5,  -0.9,  -0.7], dtype=np.float32),
    "SHORT":     np.array([+0.2,  +1.4,  -0.5], dtype=np.float32),
    "RESISTIVE": np.array([+1.1,  -0.2,  -0.3], dtype=np.float32),
    "BRIDGE":    np.array([+0.6,  +0.9,  -0.6], dtype=np.float32),
}


@dataclass
class TestPlan:
    """Which cells each pattern activates. Same across a dataset — analogous to
    the ATPG-generated scan patterns in a real DFT flow."""
    activation: np.ndarray   # (n_patterns, n_cells) in [0, 1]


def make_test_plan(design: Design, rng: np.random.Generator) -> TestPlan:
    n_cells = len(design.cells)
    P = config.N_TEST_PATTERNS
    act = np.zeros((P, n_cells), dtype=np.float32)
    for p in range(P):
        # Each pattern activates a random ~30% subset of cells.
        mask = rng.uniform(size=n_cells) < 0.30
        strength = rng.uniform(0.5, 1.0, size=n_cells).astype(np.float32)
        act[p, mask] = strength[mask]
    return TestPlan(activation=act)


def cell_fingerprints(design: Design) -> np.ndarray:
    """(n_cells, 3) nominal fingerprints per cell."""
    return np.stack([_CELL_FINGERPRINT[c.cell_type] for c in design.cells])


def simulate(
    design: Design,
    plan: TestPlan,
    defect: Optional[Defect],
    rng: np.random.Generator,
    noise_scale: float = 0.02,
) -> np.ndarray:
    """Return tester log of shape (N_TEST_PATTERNS, FEATURES_PER_PATTERN).

    Features per pattern: (mean_delay, max_delay, total_current, min_margin).
    """
    fp = cell_fingerprints(design)   # (n_cells, 3)
    activation = plan.activation      # (P, n_cells)

    # Nominal per-cell response, per pattern.
    #   response[p, c, k] = activation[p, c] * fp[c, k]
    resp = activation[:, :, None] * fp[None, :, :]  # (P, n_cells, 3)

    if defect is not None:
        weight = affected_cells(defect, design.xy)                     # (n_cells,)
        sig = _DEFECT_SIGNATURE[defect.type_name] * defect.magnitude   # (3,)
        # Multiplicative perturbation on activated + affected cells.
        perturb = 1.0 + sig[None, :] * weight[:, None]                 # (n_cells, 3)
        resp = resp * perturb[None, :, :]

    # Aggregate to pattern-level features.
    delay = resp[..., 0]              # (P, n_cells)
    current = resp[..., 1]
    margin = resp[..., 2]

    mean_delay = delay.sum(axis=1) / (activation.sum(axis=1) + 1e-6)
    max_delay = delay.max(axis=1)
    total_current = current.sum(axis=1)
    # Min margin among *activated* cells only.
    active_margin = np.where(activation > 0, margin, np.inf)
    min_margin = active_margin.min(axis=1)
    # `np.inf` sentinels can leak if a pattern activates nothing; clamp.
    min_margin = np.where(np.isfinite(min_margin), min_margin, 0.0)

    log = np.stack([mean_delay, max_delay, total_current, min_margin], axis=1).astype(np.float32)
    log += rng.normal(scale=noise_scale, size=log.shape).astype(np.float32)
    return log


def simulate_from_prediction(
    design: Design,
    plan: TestPlan,
    predicted_xy: tuple[float, float],
    predicted_type_idx: int,
    magnitude: float = 0.7,
) -> np.ndarray:
    """Deterministic version used by the physics-consistency loss / dashboard.

    No noise, fixed magnitude — the point is to compare shapes, not exact values.
    """
    defect = Defect(
        x=predicted_xy[0], y=predicted_xy[1],
        type_idx=predicted_type_idx, magnitude=magnitude,
    )
    return simulate(design, plan, defect, rng=np.random.default_rng(0), noise_scale=0.0)
