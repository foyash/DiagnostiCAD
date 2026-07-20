"""DiagnostiCAD — diagnostic dashboard.

One page, four panels:
  - Layout viewer with predicted defect heatmap overlay
  - Observed vs simulated-from-prediction tester log
  - Top-K suspect cells
  - Defect type prediction + physics-verification score
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config, inverse  # noqa: E402
from src.data.dataset import DiagnosticDataset  # noqa: E402
from src.synth import layout as synth_layout, physics as synth_physics  # noqa: E402
from src.synth.defects import Defect  # noqa: E402

st.set_page_config(page_title="DiagnostiCAD", layout="wide")


@st.cache_resource
def load_all():
    ds = DiagnosticDataset()
    model, device = inverse.load_model()
    cells = [
        synth_layout.Cell(idx=i, cell_type=str(t), x=float(xy[0]), y=float(xy[1]))
        for i, (t, xy) in enumerate(zip(ds.shared.cell_types, ds.shared.cell_xy))
    ]
    design = synth_layout.Design(cells=cells, nets=[], xy=np.asarray(ds.shared.cell_xy, dtype=np.float32))
    plan = synth_physics.TestPlan(activation=ds.shared.activation)
    history_path = config.ARTIFACTS_DIR / "train_history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else None
    return ds, model, device, design, plan, history


try:
    ds, model, device, design, plan, history = load_all()
except FileNotFoundError:
    st.error("Model or dataset missing. Run `python -m src.synth.generate` then `python -m src.train`.")
    st.stop()


st.title("DiagnostiCAD")
st.caption(
    "Cross-domain multimodal fusion for silicon defect diagnosis. "
    "Tester log → GDSII-style layout region + defect type, verified by re-running the forward physics."
)

FEAT_NAMES = ["mean_delay", "max_delay", "total_current", "min_margin"]


class UploadFormatError(ValueError):
    """Raised with a human-readable explanation when an upload can't be used."""


def _parse_uploaded(file) -> tuple[np.ndarray, dict | None, list[str]]:
    """Return (tester_log (P,F), ground_truth or None, notes) from a CSV or NPZ upload.

    `notes` are non-fatal warnings (e.g. "dropped a text column") to surface in
    the UI so silent coercion never happens.
    """
    P, F = config.N_TEST_PATTERNS, config.FEATURES_PER_PATTERN
    notes: list[str] = []
    name = file.name.lower()

    if name.endswith(".npz"):
        data = np.load(file, allow_pickle=True)
        if "tester_log" in data:
            log = np.asarray(data["tester_log"], dtype=np.float32)
        elif "tester_logs" in data:
            log = np.asarray(data["tester_logs"], dtype=np.float32)[0]
        else:
            raise UploadFormatError("NPZ must contain a 'tester_log' or 'tester_logs' array.")
        gt = None
        if "defect_xy" in data and "defect_type" in data:
            xy = np.atleast_2d(np.asarray(data["defect_xy"], dtype=np.float32))[0]
            tidx = int(np.atleast_1d(data["defect_type"])[0])
            gt = {"xy": xy, "type": config.DEFECT_TYPES[tidx]}
        return log, gt, notes

    # CSV. pandas infers a header row automatically.
    df = pd.read_csv(file)
    # If pandas read the header as data (all-numeric first line), it named the
    # columns 0..N; that's fine. Coerce every column to numeric.
    numeric = df.apply(pd.to_numeric, errors="coerce")
    # Drop columns that are entirely non-numeric — process-step names, lot IDs,
    # timestamps, etc. from a real fab export.
    text_cols = [c for c in numeric.columns if numeric[c].isna().all()]
    if text_cols:
        notes.append(f"Ignored {len(text_cols)} non-numeric column(s): "
                     f"{', '.join(map(str, text_cols[:6]))}"
                     f"{'…' if len(text_cols) > 6 else ''}.")
        numeric = numeric.drop(columns=text_cols)
    # Drop a leading index column if it looks like 0,1,2,… .
    if numeric.shape[1] == F + 1:
        first = numeric.iloc[:, 0].to_numpy()
        if np.allclose(first, np.arange(len(first)), equal_nan=False):
            notes.append("Ignored a leading row-index column.")
            numeric = numeric.iloc[:, 1:]

    if numeric.isna().any().any():
        n_bad = int(numeric.isna().sum().sum())
        raise UploadFormatError(
            f"After dropping text columns, {n_bad} cell(s) still aren't numbers. "
            f"The tester log must be purely numeric."
        )

    arr = numeric.to_numpy(dtype=np.float32)
    if arr.shape != (P, F):
        raise UploadFormatError(
            f"This file is {arr.shape[0]} rows × {arr.shape[1]} numeric columns, but the "
            f"model needs exactly {P} rows (test patterns) × {F} columns "
            f"({', '.join(FEAT_NAMES)}).\n\n"
            f"It looks like a general process/measurement export, not a tester log for "
            f"the chip this model was trained on. Use the **Download example CSV** button "
            f"to see the required format, or switch to **Simulate a defect** to generate a "
            f"valid failing die."
        )
    return arr, None, notes


# ────────────── Sample selection ──────────────
st.sidebar.header("Input source")
mode = st.sidebar.radio(
    "Source",
    ["Random failing die", "Pick by index", "Simulate a defect", "Upload tester log"],
)

gt = None            # ground truth (dict with xy/type) when known, else None
observed_log = None

if mode == "Random failing die":
    if st.sidebar.button("Draw new", type="primary") or "sample_idx" not in st.session_state:
        st.session_state["sample_idx"] = int(np.random.default_rng().integers(0, len(ds.tester_logs)))
    idx = st.session_state["sample_idx"]
    st.sidebar.write(f"Viewing dataset sample **#{idx}**")
    observed_log = ds.tester_logs[idx]
    gt = {"xy": ds.defect_xy[idx], "type": config.DEFECT_TYPES[int(ds.defect_type[idx])]}

elif mode == "Pick by index":
    idx = st.sidebar.number_input("Sample index", 0, len(ds.tester_logs) - 1, 0)
    observed_log = ds.tester_logs[idx]
    gt = {"xy": ds.defect_xy[idx], "type": config.DEFECT_TYPES[int(ds.defect_type[idx])]}

elif mode == "Simulate a defect":
    st.sidebar.caption("Inject a defect at a location you choose; the forward "
                       "physics generates a tester log, then the model diagnoses it.")
    gx = st.sidebar.slider("Defect x (cell grid)", 0.0, float(config.GRID_CELLS), 8.0, 0.25)
    gy = st.sidebar.slider("Defect y (cell grid)", 0.0, float(config.GRID_CELLS), 8.0, 0.25)
    gtype = st.sidebar.selectbox("Defect type", config.DEFECT_TYPES)
    gmag = st.sidebar.slider("Magnitude", 0.3, 1.0, 0.7, 0.05)
    gnoise = st.sidebar.slider("Sensor noise", 0.0, 0.1, 0.02, 0.005)
    d = Defect(x=gx, y=gy, type_idx=config.DEFECT_TYPES.index(gtype), magnitude=gmag)
    observed_log = synth_physics.simulate(design, plan, d, rng=np.random.default_rng(), noise_scale=gnoise)
    gt = {"xy": np.array([gx, gy], dtype=np.float32), "type": gtype}

else:  # Upload tester log
    st.sidebar.caption(
        f"Upload a {config.N_TEST_PATTERNS}×{config.FEATURES_PER_PATTERN} tester log "
        "(CSV or NPZ). Must match the trained chip's test plan."
    )
    st.sidebar.download_button(
        "Download example CSV",
        data=pd.DataFrame(ds.tester_logs[0], columns=FEAT_NAMES).to_csv(index=False),
        file_name="tester_log_template.csv",
        mime="text/csv",
    )
    up = st.sidebar.file_uploader("Tester log", type=["csv", "npz"])
    if up is None:
        st.info("Upload a tester log in the sidebar, or download the example CSV to see the expected format.")
        st.stop()
    try:
        observed_log, gt, notes = _parse_uploaded(up)
    except UploadFormatError as e:
        st.error(str(e))
        st.stop()
    except Exception as e:
        st.error(f"Could not read the file: {e}")
        st.stop()
    for note in notes:
        st.warning(note)

observed_log = np.asarray(observed_log, dtype=np.float32)

# ────────────── Run diagnosis ──────────────
diagnosis = inverse.diagnose(
    model=model,
    layout_img=ds.shared.layout_img,
    tester_log=observed_log,
    cell_xy=ds.shared.cell_xy,
    device=device,
)
verify = inverse.forward_verify(diagnosis, observed_log, design, plan)

# ────────────── Top strip: metrics ──────────────
c1, c2, c3, c4 = st.columns(4)
if gt is not None:
    c1.metric("True defect type", gt["type"])
    c2.metric("Predicted type", diagnosis.predicted_type,
              delta="match" if diagnosis.predicted_type == gt["type"] else "mismatch")
    dist = float(np.linalg.norm(np.array(diagnosis.predicted_xy_grid) - gt["xy"]))
    c3.metric("Localization error", f"{dist:.2f} cells")
else:
    c1.metric("True defect type", "unknown", help="No ground truth for uploaded data.")
    c2.metric("Predicted type", diagnosis.predicted_type)
    c3.metric("Localization error", "—", help="No ground truth to compare against.")
c4.metric("Forward-sim cosine", f"{verify['cosine_similarity']:.3f}",
          help="How well the observed tester log matches what our predicted defect would produce. "
               "When there's no ground truth, this is your main confidence signal.")

# ────────────── Layout viewer w/ heatmap overlay ──────────────
left, right = st.columns([1.1, 1])

with left:
    st.subheader("Layout & defect heatmap")
    # Build an RGB base image from the layout channels — different layers as hues.
    layout_np = ds.shared.layout_img.numpy()
    rgb = np.zeros((config.LAYOUT_RES, config.LAYOUT_RES, 3), dtype=np.float32)
    # Metals: pick 3 layers and assign to R/G/B; cell layer is added to all with lower gain.
    metal_layers = layout_np[:-1]
    for i, ch in enumerate(metal_layers[:3]):
        rgb[..., i] = np.maximum(rgb[..., i], ch * 0.7)
    rgb += layout_np[-1][..., None] * 0.15
    rgb = np.clip(rgb, 0, 1)

    heat = diagnosis.heatmap
    heat_norm = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)

    fig = px.imshow(rgb, origin="lower")
    fig.add_trace(go.Heatmap(
        z=heat_norm, colorscale="Hot", showscale=True,
        opacity=0.55, zmin=0, zmax=1, name="risk",
    ))
    scale = config.LAYOUT_RES / config.GRID_CELLS
    if gt is not None:
        fig.add_trace(go.Scatter(
            x=[gt["xy"][0] * scale], y=[gt["xy"][1] * scale],
            mode="markers", marker=dict(color="cyan", size=14, symbol="x", line=dict(width=2, color="black")),
            name="ground truth",
        ))
    fig.add_trace(go.Scatter(
        x=[diagnosis.predicted_xy_px[0]], y=[diagnosis.predicted_xy_px[1]],
        mode="markers", marker=dict(color="lime", size=14, symbol="circle-open", line=dict(width=3)),
        name="predicted",
    ))
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Top suspect cells** (weighted by proximity to prediction)")
    cell_types = ds.shared.cell_types
    suspects = [
        {"cell_idx": ci, "cell_type": str(cell_types[ci]),
         "x": float(ds.shared.cell_xy[ci][0]), "y": float(ds.shared.cell_xy[ci][1]),
         "suspicion": w}
        for ci, w in diagnosis.top_cells
    ]
    st.dataframe(suspects, use_container_width=True)

# ────────────── Right column: tester logs and type probs ──────────────
with right:
    st.subheader("Tester log — observed vs simulated-from-prediction")
    feat_names = FEAT_NAMES
    fig2 = make_subplots(rows=4, cols=1, shared_xaxes=True, subplot_titles=feat_names, vertical_spacing=0.06)
    sim = verify["simulated"]
    for i, name in enumerate(feat_names):
        fig2.add_trace(go.Scatter(y=observed_log[:, i], name=f"obs {name}", line=dict(color="#1f77b4")),
                       row=i + 1, col=1)
        fig2.add_trace(go.Scatter(y=sim[:, i], name=f"sim {name}", line=dict(color="#ff7f0e", dash="dash")),
                       row=i + 1, col=1)
    fig2.update_layout(height=520, showlegend=False, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("**Defect-type probabilities**")
    type_df = [{"type": t, "prob": p} for t, p in zip(config.DEFECT_TYPES, diagnosis.type_probs)]
    fig3 = px.bar(type_df, x="prob", y="type", orientation="h")
    fig3.update_layout(height=200, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig3, use_container_width=True)

# ────────────── Training history ──────────────
with st.expander("Training curves"):
    if history is None:
        st.info("No training history on disk yet.")
    else:
        h = history
        cols = st.columns(3)
        cols[0].line_chart({"train_loc": [x["train_loc"] for x in h],
                            "val_loc_bce": [x["val_loc_bce"] for x in h]})
        cols[1].line_chart({"train_type_acc": [x["train_type_acc"] for x in h],
                            "val_type_acc": [x["val_type_acc"] for x in h]})
        cols[2].line_chart({"val_loc_dist_cells": [x["val_loc_dist_cells"] for x in h]})
