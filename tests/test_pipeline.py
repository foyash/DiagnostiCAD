"""End-to-end pipeline smoke tests."""

import numpy as np
import torch

from src import config
from src.data.dataset import DiagnosticDataset
from src.models.diagnostic_net import DiagnosticNet
from src.synth import defects, layout, physics
from src.synth.generate import generate_dataset


def test_forward_physics_shifts_with_defect():
    """A defect should move the tester log away from the nominal baseline
    in a direction consistent with its type signature."""
    rng = np.random.default_rng(0)
    design = layout.random_design(rng)
    plan = physics.make_test_plan(design, rng)
    nominal = physics.simulate(design, plan, defect=None, rng=rng, noise_scale=0.0)

    d = defects.Defect(x=8.0, y=8.0, type_idx=0, magnitude=1.0)  # OPEN
    perturbed = physics.simulate(design, plan, defect=d, rng=rng, noise_scale=0.0)
    diff = perturbed - nominal
    # OPEN signature is (+delay, -current, -margin). Delay should net positive
    # summed across activated patterns; current should net negative.
    assert diff[:, 0].sum() > 0, "OPEN defect should increase delay overall"
    assert diff[:, 2].sum() < 0, "OPEN defect should decrease current overall"


def test_model_forward_shapes():
    model = DiagnosticNet(dim=64)
    layout_batch = torch.randn(2, config.LAYOUT_LAYERS, config.LAYOUT_RES, config.LAYOUT_RES)
    tester = torch.randn(2, config.N_TEST_PATTERNS, config.FEATURES_PER_PATTERN)
    heat, type_logits = model(layout_batch, tester)
    assert heat.shape == (2, config.LAYOUT_RES, config.LAYOUT_RES)
    assert type_logits.shape == (2, len(config.DEFECT_TYPES))


def test_dataset_end_to_end(tmp_path, monkeypatch):
    """Generate a tiny dataset and confirm the Dataset can iterate it."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DATASET_SIZE", 40)
    generate_dataset(n=40)
    ds = DiagnosticDataset(npz_path=tmp_path / "synth.npz")
    item = ds[0]
    assert item["tester"].shape == (config.N_TEST_PATTERNS, config.FEATURES_PER_PATTERN)
    assert item["heatmap"].shape == (config.LAYOUT_RES, config.LAYOUT_RES)
    assert 0 <= int(item["defect_type"]) < len(config.DEFECT_TYPES)
