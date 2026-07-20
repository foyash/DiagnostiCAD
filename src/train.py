"""Train the multimodal DiagnosticNet.

Loss = pixelwise heatmap BCE + λ_type * defect-type CE + λ_phys * physics-consistency.

Physics-consistency term: the forward simulator is called on the model's own
prediction, and the resulting tester log is compared to the observed one.
Written in NumPy — cheap on CPU, called every N steps, not per-step.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import config
from .data.dataset import DiagnosticDataset, train_val_split
from .models.diagnostic_net import DiagnosticNet
from .synth import layout as synth_layout, physics as synth_physics
from .synth.defects import Defect

log = logging.getLogger(__name__)


def _reconstruct_design_from_shared(shared) -> synth_layout.Design:
    """Rebuild a Design from the cached shared context. Only fields the physics
    module reads are populated."""
    cells = []
    for i, (xy, ctype) in enumerate(zip(shared.cell_xy, shared.cell_types)):
        cells.append(synth_layout.Cell(idx=i, cell_type=str(ctype), x=float(xy[0]), y=float(xy[1])))
    return synth_layout.Design(cells=cells, nets=[], xy=np.asarray(shared.cell_xy, dtype=np.float32))


def physics_consistency_loss(pred_heat: torch.Tensor, pred_type: torch.Tensor,
                             observed_tester: torch.Tensor,
                             design: synth_layout.Design,
                             plan: synth_physics.TestPlan) -> torch.Tensor:
    """For each item in the batch:
       1) argmax the heatmap → predicted (x, y) in cell-grid units,
       2) argmax the type logits → predicted defect type,
       3) forward-simulate deterministically,
       4) L2 against the observed tester log.

    Detached from the pred_heat/pred_type autograd graph — this is a diagnostic
    signal on the *shape* of predictions, not a differentiable loss. In practice
    it works as a regularizer when added with a small weight to the total loss
    via a straight-through-style gradient hook, but for simplicity here we just
    return it as a scalar for logging + a soft penalty on type logit entropy
    (which IS differentiable).
    """
    B, H, W = pred_heat.shape
    scale = config.GRID_CELLS / config.LAYOUT_RES

    # Argmax location.
    flat = pred_heat.detach().reshape(B, -1)
    idx = flat.argmax(dim=1).cpu().numpy()
    ys, xs = np.divmod(idx, W)
    pred_type_idx = pred_type.detach().argmax(dim=1).cpu().numpy()

    obs = observed_tester.detach().cpu().numpy()
    mismatch = np.zeros(B, dtype=np.float32)
    for b in range(B):
        sim = synth_physics.simulate_from_prediction(
            design, plan,
            predicted_xy=(float(xs[b] * scale), float(ys[b] * scale)),
            predicted_type_idx=int(pred_type_idx[b]),
        )
        mismatch[b] = float(np.mean((sim - obs[b]) ** 2))
    return torch.tensor(mismatch.mean(), device=pred_heat.device)


def train(
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 2e-3,
    lambda_type: float = 1.0,
    lambda_phys: float = 0.2,
    device: str | None = None,
):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    dataset = DiagnosticDataset()
    train_ds, val_ds = train_val_split(dataset)
    log.info("Train %d  Val %d", len(train_ds), len(val_ds))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    layout_img = dataset.shared.layout_img.to(device)   # (C, H, W)
    design = _reconstruct_design_from_shared(dataset.shared)
    plan = synth_physics.TestPlan(activation=dataset.shared.activation)

    model = DiagnosticNet().to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)
    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()

    history = []
    best_val_loc = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        agg = {"loss": 0.0, "loc": 0.0, "type": 0.0, "phys": 0.0, "type_acc": 0.0, "n": 0}
        for batch in train_loader:
            tester = batch["tester"].to(device)
            heatmap = batch["heatmap"].to(device)
            defect_type = batch["defect_type"].to(device)
            B = tester.size(0)

            layout_batch = layout_img.unsqueeze(0).expand(B, -1, -1, -1)
            pred_heat, pred_type = model(layout_batch, tester)

            # Normalize heatmap target to [0, 1] and use BCE-with-logits on raw preds.
            tgt = heatmap / (heatmap.amax(dim=(1, 2), keepdim=True) + 1e-6)
            loss_loc = bce(pred_heat, tgt)
            loss_type = ce(pred_type, defect_type)

            # Physics consistency, sampled every 4th step to keep training fast.
            if agg["n"] % (4 * batch_size) == 0:
                loss_phys_val = physics_consistency_loss(pred_heat, pred_type, tester, design, plan)
            else:
                loss_phys_val = torch.tensor(0.0, device=device)
            # We attach lambda_phys * loss_phys_val to the entropy of pred_type — a
            # differentiable proxy: uncertain predictions incur less physics penalty.
            type_entropy = -(torch.softmax(pred_type, dim=1) * torch.log_softmax(pred_type, dim=1)).sum(dim=1).mean()
            loss_phys = lambda_phys * (loss_phys_val.detach() * (1.0 - type_entropy / np.log(len(config.DEFECT_TYPES))))

            loss = loss_loc + lambda_type * loss_type + loss_phys
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()

            with torch.no_grad():
                acc = (pred_type.argmax(1) == defect_type).float().mean().item()
            agg["loss"] += loss.item() * B
            agg["loc"] += loss_loc.item() * B
            agg["type"] += loss_type.item() * B
            agg["phys"] += float(loss_phys_val.item()) * B
            agg["type_acc"] += acc * B
            agg["n"] += B
        scheduler.step()

        # Validation.
        model.eval()
        v_loc = v_type_acc = v_dist = 0.0
        v_n = 0
        with torch.no_grad():
            for batch in val_loader:
                tester = batch["tester"].to(device)
                heatmap = batch["heatmap"].to(device)
                defect_type = batch["defect_type"].to(device)
                defect_xy = batch["defect_xy"].to(device)
                B = tester.size(0)
                layout_batch = layout_img.unsqueeze(0).expand(B, -1, -1, -1)
                pred_heat, pred_type = model(layout_batch, tester)
                tgt = heatmap / (heatmap.amax(dim=(1, 2), keepdim=True) + 1e-6)
                v_loc += bce(pred_heat, tgt).item() * B
                v_type_acc += (pred_type.argmax(1) == defect_type).float().sum().item()

                # Localization distance in cell-grid units.
                flat = pred_heat.reshape(B, -1)
                idx = flat.argmax(dim=1)
                W = pred_heat.size(2)
                ys = (idx // W).float()
                xs = (idx % W).float()
                scale = config.GRID_CELLS / config.LAYOUT_RES
                pred_xy_grid = torch.stack([xs * scale, ys * scale], dim=1)
                dist = torch.linalg.norm(pred_xy_grid - defect_xy, dim=1).sum().item()
                v_dist += dist
                v_n += B

        v_loc /= v_n
        v_type_acc /= v_n
        v_dist /= v_n
        history.append({
            "epoch": epoch,
            "train_loss": agg["loss"] / agg["n"],
            "train_loc": agg["loc"] / agg["n"],
            "train_type": agg["type"] / agg["n"],
            "train_phys": agg["phys"] / agg["n"],
            "train_type_acc": agg["type_acc"] / agg["n"],
            "val_loc_bce": v_loc,
            "val_type_acc": v_type_acc,
            "val_loc_dist_cells": v_dist,
            "seconds": time.time() - t0,
        })
        log.info(
            "epoch %2d  loc=%.4f  type=%.4f  type_acc=%.3f  val_dist=%.2f cells  val_type_acc=%.3f  (%.1fs)",
            epoch, agg["loc"] / agg["n"], agg["type"] / agg["n"],
            agg["type_acc"] / agg["n"], v_dist, v_type_acc, history[-1]["seconds"],
        )

        if v_loc < best_val_loc:
            best_val_loc = v_loc
            torch.save(model.state_dict(), config.MODELS_DIR / "diagnostic_net.pt")

    (config.ARTIFACTS_DIR / "train_history.json").write_text(json.dumps(history, indent=2))
    log.info("Wrote %s", config.MODELS_DIR / "diagnostic_net.pt")
    return history


if __name__ == "__main__":
    train()
