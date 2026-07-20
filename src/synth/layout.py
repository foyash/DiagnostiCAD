"""Synthetic GDSII-like layout.

We work in two representations of the same design:

  1. Structural: dataclasses (Cell, Net) — used by the physics simulator.
  2. Rasterized: (L, H, W) numpy float32 image — fed to the CNN encoder.

Real GDSII parsers (gdstk / gdspy) could replace `random_design()` with a real
file import; the rest of the pipeline sees only the two representations above.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from .. import config


@dataclass
class Cell:
    idx: int
    cell_type: str
    x: float      # in cell-grid units, [0, GRID_CELLS)
    y: float


@dataclass
class Net:
    idx: int
    driver: int
    sinks: List[int]
    layer: int    # metal layer 0..LAYOUT_LAYERS-2 (last channel reserved for cells)


@dataclass
class Design:
    cells: List[Cell]
    nets: List[Net]
    # Denormalized cell coords for physics lookups.
    xy: np.ndarray = field(default=None, repr=False)  # (n_cells, 2)


def random_design(rng: np.random.Generator) -> Design:
    """Place cells on a jittered grid; wire ~1.6× as many nets as cells."""
    n = config.GRID_CELLS
    cells: List[Cell] = []
    for i in range(n):
        for j in range(n):
            ctype = rng.choice(config.CELL_TYPES, p=[0.45, 0.20, 0.15, 0.10, 0.10])
            # Jitter within the cell tile so the rasterization isn't grid-perfect.
            jx = i + rng.uniform(0.15, 0.85)
            jy = j + rng.uniform(0.15, 0.85)
            cells.append(Cell(idx=len(cells), cell_type=ctype, x=jx, y=jy))
    xy = np.array([[c.x, c.y] for c in cells], dtype=np.float32)

    n_nets = int(len(cells) * 1.6)
    nets: List[Net] = []
    for k in range(n_nets):
        driver = int(rng.integers(0, len(cells)))
        # Pick sinks by proximity (real designs are locality-biased routing).
        d2 = np.sum((xy - xy[driver]) ** 2, axis=1)
        d2[driver] = np.inf
        n_sinks = int(rng.integers(1, 4))
        sinks = np.argsort(d2)[: min(n_sinks * 3, 6)]
        sinks = list(map(int, rng.choice(sinks, size=n_sinks, replace=False)))
        layer = int(rng.integers(0, max(1, config.LAYOUT_LAYERS - 1)))
        nets.append(Net(idx=k, driver=driver, sinks=sinks, layer=layer))
    return Design(cells=cells, nets=nets, xy=xy)


def _draw_line(img: np.ndarray, p0: Tuple[float, float], p1: Tuple[float, float], value: float = 1.0):
    """Draw a thin line onto a 2-D layer with Bresenham-ish sampling."""
    x0, y0 = p0
    x1, y1 = p1
    length = max(abs(x1 - x0), abs(y1 - y0))
    steps = max(int(length * 2), 2)
    xs = np.linspace(x0, x1, steps)
    ys = np.linspace(y0, y1, steps)
    ix = np.clip(xs.astype(int), 0, img.shape[1] - 1)
    iy = np.clip(ys.astype(int), 0, img.shape[0] - 1)
    img[iy, ix] = np.maximum(img[iy, ix], value)


def rasterize(design: Design) -> np.ndarray:
    """Return an (LAYERS, H, W) float32 image.

    Layer 0..L-2: metal layers, each with the nets routed on that layer.
    Layer L-1:   cells, encoded as one-hot intensity (cell type index / len).
    """
    H = W = config.LAYOUT_RES
    scale = W / config.GRID_CELLS  # cells → pixels
    img = np.zeros((config.LAYOUT_LAYERS, H, W), dtype=np.float32)

    # Metal layers.
    for net in design.nets:
        driver_xy = design.xy[net.driver] * scale
        for sink_idx in net.sinks:
            sink_xy = design.xy[sink_idx] * scale
            # L-shaped routing: horizontal then vertical (typical Manhattan).
            corner = (sink_xy[0], driver_xy[1])
            _draw_line(img[net.layer], tuple(driver_xy), corner, 1.0)
            _draw_line(img[net.layer], corner, tuple(sink_xy), 1.0)

    # Cell layer.
    ctype_idx = {t: i for i, t in enumerate(config.CELL_TYPES)}
    cell_layer = img[-1]
    half = max(int(0.35 * scale), 1)
    for c in design.cells:
        cx = int(c.x * scale)
        cy = int(c.y * scale)
        x0, x1 = max(0, cx - half), min(W, cx + half + 1)
        y0, y1 = max(0, cy - half), min(H, cy + half + 1)
        cell_layer[y0:y1, x0:x1] = (ctype_idx[c.cell_type] + 1) / len(config.CELL_TYPES)

    return img
