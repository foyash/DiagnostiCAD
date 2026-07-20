"""Inverse-physics inference and verification.

Given a tester log and the trained fusion model:

  1. `diagnose()` runs the model, decodes (x, y) from the heatmap argmax, and
     returns a Diagnosis: location, type, confidence, top-K suspect cells.

  2. `forward_verify()` re-simulates the tester log that a defect at the
     predicted location + type would have produced, and compares to the
     observed log. High similarity → the physics agrees with the model's
     guess.

Together these are the "inverse physics" story: not just a black-box
prediction, but a prediction that survives being re-run through the forward
model.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List

import numpy as np
import torch

from . import config
from .models.diagnostic_net import DiagnosticNet
from .synth import layout as synth_layout, physics as synth_physics
from .synth.defects import Defect, affected_cells


@dataclass
class Diagnosis:
    predicted_xy_grid: tuple[float, float]   # in cell-grid units
    predicted_xy_px: tuple[int, int]          # in rasterized-layout pixels
    type_probs: List[float]                   # over config.DEFECT_TYPES
    predicted_type: str
    heatmap: np.ndarray                       # (H, W) probability-like
    top_cells: List[tuple[int, float]]        # (cell_idx, weight)

    def as_dict(self):
        d = asdict(self)
        d["heatmap"] = None  # too large to jsonify
        return d


def load_model(path=None, device: str | None = None) -> tuple[DiagnosticNet, str]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = DiagnosticNet().to(device)
    ckpt = torch.load(path or (config.MODELS_DIR / "diagnostic_net.pt"),
                      map_location=device, weights_only=True)
    model.load_state_dict(ckpt)
    model.eval()
    return model, device


def diagnose(
    model: DiagnosticNet,
    layout_img: torch.Tensor,
    tester_log: np.ndarray,
    cell_xy: np.ndarray,
    device: str = "cpu",
    top_k: int = 5,
) -> Diagnosis:
    with torch.no_grad():
        layout_batch = layout_img.unsqueeze(0).to(device)                          # (1, C, H, W)
        tester_batch = torch.from_numpy(tester_log).unsqueeze(0).to(device)        # (1, P, F)
        pred_heat, pred_type = model(layout_batch, tester_batch)
    heat = torch.sigmoid(pred_heat[0]).cpu().numpy()          # (H, W)
    probs = torch.softmax(pred_type[0], dim=0).cpu().numpy()
    idx = int(np.argmax(heat))
    H, W = heat.shape
    py, px = divmod(idx, W)
    scale = config.GRID_CELLS / config.LAYOUT_RES
    xy_grid = (px * scale, py * scale)
    # Top-K cells ranked by their spatial proximity to the predicted defect
    # weighted by the same Gaussian falloff the physics uses.
    dummy = Defect(x=xy_grid[0], y=xy_grid[1],
                   type_idx=int(np.argmax(probs)), magnitude=1.0)
    weights = affected_cells(dummy, cell_xy)
    top_idx = np.argsort(weights)[::-1][:top_k]
    top_cells = [(int(i), float(weights[i])) for i in top_idx]
    return Diagnosis(
        predicted_xy_grid=xy_grid,
        predicted_xy_px=(int(px), int(py)),
        type_probs=probs.tolist(),
        predicted_type=config.DEFECT_TYPES[int(np.argmax(probs))],
        heatmap=heat,
        top_cells=top_cells,
    )


def forward_verify(
    diagnosis: Diagnosis,
    observed_tester_log: np.ndarray,
    design: synth_layout.Design,
    plan: synth_physics.TestPlan,
) -> dict:
    """Simulate the predicted defect forward and score similarity to observed."""
    type_idx = int(np.argmax(diagnosis.type_probs))
    sim = synth_physics.simulate_from_prediction(
        design, plan,
        predicted_xy=diagnosis.predicted_xy_grid,
        predicted_type_idx=type_idx,
    )
    # Normalize both to zero-mean before comparing so absolute bias doesn't
    # dominate — we care about *shape* agreement.
    obs = observed_tester_log - observed_tester_log.mean()
    sim0 = sim - sim.mean()
    denom = (np.linalg.norm(obs) * np.linalg.norm(sim0)) + 1e-8
    cosine = float(np.sum(obs * sim0) / denom)
    rmse = float(np.sqrt(np.mean((observed_tester_log - sim) ** 2)))
    return {"simulated": sim, "cosine_similarity": cosine, "rmse": rmse}
