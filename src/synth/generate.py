"""Batch-generate paired samples and cache to disk.

Shared across all samples: one Design (the "chip"), one TestPlan (the "ATPG
patterns"). Varied per sample: the injected defect, and the noise realization.

This mirrors real diagnosis: the design and test suite are fixed, dies vary.
"""

from __future__ import annotations

import numpy as np
from tqdm import tqdm

from .. import config
from . import defects, layout, physics


def generate_dataset(n: int | None = None, seed: int = config.RANDOM_SEED):
    n = n or config.DATASET_SIZE
    rng = np.random.default_rng(seed)

    design = layout.random_design(rng)
    plan = physics.make_test_plan(design, rng)
    layout_img = layout.rasterize(design)

    tester_logs = np.zeros((n, config.N_TEST_PATTERNS, config.FEATURES_PER_PATTERN), dtype=np.float32)
    heatmaps = np.zeros((n, config.LAYOUT_RES, config.LAYOUT_RES), dtype=np.float32)
    defect_xy = np.zeros((n, 2), dtype=np.float32)
    defect_type = np.zeros((n,), dtype=np.int64)
    defect_mag = np.zeros((n,), dtype=np.float32)

    for i in tqdm(range(n), desc="synth"):
        d = defects.random_defect(rng)
        tester_logs[i] = physics.simulate(design, plan, d, rng)
        heatmaps[i] = defects.heatmap_target(d)
        defect_xy[i] = (d.x, d.y)
        defect_type[i] = d.type_idx
        defect_mag[i] = d.magnitude

    out = config.DATA_DIR / "synth.npz"
    np.savez_compressed(
        out,
        tester_logs=tester_logs,
        heatmaps=heatmaps,
        defect_xy=defect_xy,
        defect_type=defect_type,
        defect_mag=defect_mag,
        layout_img=layout_img,
        activation=plan.activation,
        cell_xy=design.xy,
        cell_types=np.array([c.cell_type for c in design.cells]),
    )
    print(f"Wrote {out}  |  {n} samples, {layout_img.shape} layout, {tester_logs.shape} tester logs")


if __name__ == "__main__":
    generate_dataset()
