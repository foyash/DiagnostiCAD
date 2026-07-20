# DiagnostiCAD — Tester Logs ↔ GDSII Layout

Cross-domain multimodal fusion for silicon defect diagnosis. Given a failing
die's post-silicon tester log, localize the responsible region on the physical
layout and classify the defect type. The forward problem (layout → tester log)
is a well-established physics simulation; **inverse** (tester log → layout
region) is the interesting one, and the one this project attacks.

## Why this is hard

The two modalities live in totally different spaces:

| Modality | Space | Typical shape |
|---|---|---|
| **Tester log** | temporal / electrical | `(T test patterns, F measurements)` per die — delay, current, voltage margins |
| **GDSII layout** | 2-D spatial / geometric | polygons on `L` mask layers, rasterizable to an image or expressible as a cell-net graph |

There is no shared coordinate system. A late transition on pattern `P17` doesn't
tell you *which xy square millimeter of layout* it came from — the relationship
was baked in by the fab process and the test-pattern-to-scan-cell mapping. A
model has to learn the correspondence.

That's what "fusion" means here: not concatenating feature vectors, but
learning a **joint representation** in which points close in embedding space
correspond to *physically consistent* (layout region, electrical signature)
pairs.

## Data: synthetic paired generator

Real paired (layout ↔ tester log) datasets are IP-locked and nonexistent
publicly. `src/synth/` generates the pair from a physics-lite forward model:

```
layout = grid of standard cells + routed nets on L layers
    │
    ▼
inject_defect(type ∈ {OPEN, SHORT, RESISTIVE, BRIDGE}, location=(x,y))
    │
    ▼
forward_simulate(layout, defect, test_patterns) → tester_log
```

The forward model is deliberately simple:
- Each cell has a nominal (delay, current) fingerprint by type.
- Each test pattern activates a subset of cells; the tester log for that
  pattern is the sum of activated-cell responses plus Gaussian noise.
- A defect at `(x, y)` perturbs cells within radius `r`:
  - `OPEN` — kills a net → activated cells downstream produce zero response.
  - `SHORT` — bridges two adjacent nets → adds a current spike.
  - `RESISTIVE` — increases path delay proportional to defect magnitude.
  - `BRIDGE` — cross-couples two cells' responses.

This is not SPICE. It's chosen to give the multimodal model *learnable but
non-trivial* correspondences: the tester-log perturbation pattern encodes the
defect type strongly, and the perturbation *magnitude on each pattern* encodes
the defect location (through which cells that pattern activates).

## Model

```
              ┌──────────────────┐
    layout →  │  LayoutCNN       │──┐
              │  (rasterized     │  │
              │   multi-layer)   │  │      ┌─────────────────┐
              └──────────────────┘  ├────▶ │ Cross-attention │
              ┌──────────────────┐  │      │     fusion      │──┐
   tester  →  │  TesterCNN       │──┘      └─────────────────┘  │
    log       │  (1-D over       │                              │
              │   patterns)      │                              │
              └──────────────────┘                              │
                                                                ▼
                                    ┌──────────────┐   ┌────────────────┐
                                    │ Heatmap head │   │ Type head      │
                                    │ (H×W over    │   │ 4-way softmax  │
                                    │  layout)     │   │                │
                                    └──────────────┘   └────────────────┘
```

**Losses:**
1. `L_loc` — pixelwise BCE against a Gaussian target centered on true (x,y).
2. `L_type` — cross-entropy on defect type.
3. `L_phys` — *physics-consistency*. From the predicted heatmap argmax + type,
   re-run the forward simulator to get a "predicted tester log," compare to
   observed. Penalizes predictions the physics disagrees with.

`L_total = L_loc + λ_type · L_type + λ_phys · L_phys`

The physics loss is what makes this "inverse physics modeling" rather than
generic multi-task learning. The model isn't just correlating modalities — it's
being penalized when its inverse guess would not have produced the observed
forward evidence.

## Dashboard

`app/streamlit_app.py` — one page, four panels:

- Layout viewer with predicted defect heatmap overlay.
- Tester log (observed) vs (simulated-from-prediction) side by side.
- Top-K suspect cells table.
- Defect type prediction + confidence.

Upload a `.npz` produced by the generator (or click "Sample new failing die")
and you get a full diagnosis in one shot.

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.synth.generate          # build 2,000 synthetic paired samples
python -m src.train                   # train fusion model (~2 min on CPU)
streamlit run app/streamlit_app.py    # dashboard
```

## Not attempted here

- Real GDSII parsing. `gdstk` / `gdspy` can round-trip actual .gds files; the
  rasterizer in `src/synth/layout.py` was written so plugging that in later
  changes only the layout-generation entry point, not the model.
- SPICE-accurate physics. The forward model is intentionally toy so the
  interesting behavior (multimodal correspondence learning) is what the model
  actually has to solve.
- Real DFT scan-pattern-to-cell mapping. In production diagnosis flows this
  mapping is known from the ATPG tool. Here we mimic it stochastically.

## References worth reading

- Cheng et al., *Machine learning-based defect diagnosis for volume production*,
  ITC (2020).
- Huang et al., *Neural network based diagnosis of scan chain faults*, VTS.
- Karpatne et al., *Physics-informed machine learning: a survey*, 2021.
