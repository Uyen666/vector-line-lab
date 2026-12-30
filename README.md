<div align="center">

# VectorLineLab

**Text-to-Clean-Vector-Lineart from Scratch — Editable Variable-Width Cubic Bézier Curves, 4-Stage Drawing Process, and HD Timelapse Export**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch CUDA 12.8](https://img.shields.io/badge/PyTorch-CUDA%2012.8-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/Tests-4%2F4%20Passing-brightgreen.svg)](tests/test_pipeline.py)

**English** | [繁體中文](README.zh-TW.md)

<br/>

<img src="assets/demo_animagine_catgirl.gif" width="460" alt="VectorLineLab 4-Stage Variable-Width Vector Lineart Process" />

*Generated locally from scratch from the text prompt **"戴著耳機的貓娘頭像"** (`Animagine XL 4.0` on an RTX 5070 Laptop 8 GB GPU) — 174 variable-width cubic Bézier strokes, 4-stage process ([Download 768×768 H.264 MP4](demo_animagine_catgirl.mp4)).*

</div>

---

## Why VectorLineLab?

Most AI illustration tools fall into one of three traps:
1. **Pixel Diffusion Models** output flat rasters — you cannot drag a single hair curve or scale cleanly to infinity.
2. **Naive Differentiable Vectorizers** scatter random curves to minimize pixel MSE — producing uneditable *"spaghetti topology"*, fragmented micro-strokes, and collapsed line widths.
3. **Post-Hoc Timelapse Videos** render closed MP4 animations (often with mismatched rough sketches) — great for views, useless for real editing or paint-bucket coloring.

**VectorLineLab** takes a **Topology-First** approach: type a text prompt, generate crisp Japanese anime lineart locally on an **8 GB VRAM GPU**, and convert it into **mathematically editable variable-width cubic Bézier curves** $B(t), W(t)$ with a **4-stage vector drawing process**, **live browser control-point editing**, **paint-bucket flatting verification**, and **one-click SVG / MP4 / WebM export**.

> **Real Sample Output**: Check [`demo_animagine_catgirl.mp4`](demo_animagine_catgirl.mp4) — a 768×768 @ 30 FPS H.264 4-stage vector drawing process generated locally from the prompt *"戴著耳機的貓娘頭像"* (`Animagine XL 4.0` on an RTX 5070 Laptop 8 GB GPU).

---

## Key Features

### 1. From-Scratch Text-to-Lineart (Runs on 8 GB VRAM)
- **Animagine XL 4.0 (SDXL)**: Tuned with Danbooru lineart tags and anti-shading / anti-screentone negative prompts, using `enable_model_cpu_offload()` + VAE slicing/tiling to run comfortably inside 8 GB VRAM.
- **SD-Turbo**: 4-step sub-second preview mode (`< 1s` warm inference) for rapid iteration.
- **Bilingual Prompt Support**: Built-in Chinese-to-English illustration concept mapping alongside native English / Danbooru tag input.

### 2. Topology-First Variable-Width Cubic Bézier Pipeline
- **Solid-Fill Separation**: Uses Euclidean Distance Transform (EDT) to separate thick black fills (pupils, hair shadows) from single-spine strokes so dark masses don't collapse into ugly twig skeletons.
- **Junction Continuity & Gap Closing**: Prunes thinning spurs, merges aligned branches across X/T-junctions into long sweeping strokes, and snaps micro-gaps along outward tangents (including V-shaped chin/ear corners) for leak-free paint-bucket coloring.
- **Cusp-Preserving Variable-Width Fitting**: Detects sharp corners/cusps before fitting piecewise cubic Bézier paths $B(t)$ and cubic Bernstein width profiles $W(t)$ directly from local EDT radii.

### 3. Real 4-Stage Vector Drawing Process & Interactive Web Studio
Every stroke is a live mathematical curve — **not** a baked raster video:
- **Stage 1 — Construction Guides**: Bounding proportion box, PCA central symmetry axis, mass-blocking ellipses, and dominant gesture chords.
- **Stage 2 — Rough Pencil Draft**: Simplified coarse cubic arcs with subtle hand-sketched tangent overshoot.
- **Stage 3 — Progressive Variable-Width Inking**: 60 FPS animated pen-tip playback following nearest-neighbor hand flow from Tier 1 (main contours) → Tier 2 (features) → Tier 3 (details).
- **Stage 4 — Draft Fade-Out & Solid Fills**: Construction guides and pencil draft smoothly fade away as solid ink fills appear.
- **Live Browser Editing**: Click any stroke to inspect its exact $B(t)$ and $W(t)$ equations, drag $P_0 \dots P_3$ control handles in real time, and test enclosed flatting regions with the built-in paint bucket.

### 4. Multi-Track Export (Solving the SVG 1.1 Variable-Width Tradeoff)
Standard SVG 1.1 `<path>` elements cannot natively vary `stroke-width` along a single centerline. VectorLineLab solves this with **three SVG export tracks + two HD video formats**:
- **4-Layer Process SVG**: Preserves separate `<g>` layers for Construction Guides, Rough Draft, Solid Fills, and Variable-Width Ink.
- **Tapered Envelope SVG**: Closed filled outlines preserving 100% of hand-drawn pen pressure for browsers, Figma, and Adobe Illustrator.
- **Editable Centerline SVG**: Single-spine cubic paths (with embedded `data-widths` JSON metadata) for Clip Studio Paint vector layers and Inkscape.
- **HD Process Video (MP4 H.264 & WebM VP9)**: Incremental OpenCV + FFmpeg rendering at `768×768` or `1024×1024` @ 30 FPS, preserving any live browser control-point edits.

### 5. Novel Mode — ESVE v2: Evolutionary Stochastic Vector Equilibrium (Stroke-Space Consensus)
Beyond post-hoc stroke ordering, VectorLineLab introduces **ESVE v2**, a causal blank-canvas drawing engine with no pre-baked target image:
- **Stroke-Space Multi-Future Consensus & Epistemic Uncertainty Field**: Each round samples $K$ parallel stochastic futures conditioned on the *current* crisp vector canvas (`Animagine XL 4.0` default, or fast `SD-Turbo`). Sharp cubic Bézier curves are extracted directly from the consensus-selected anchor (avoiding pixel-averaging blob blur), then scored and filtered in *stroke space* against the $K$-future consensus field $\mu(x,y)$ and uncertainty field $U(x,y)$.
- **Deduplicated Darwinian Stroke Ledger**: Tracks persistent stroke lineages across rounds (`BORN`, `MUTATED`, `SURVIVED`, `ERASED`) via symmetric Chamfer matching with spatial deduplication — collapsing epistemic uncertainty monotonically (`69.8% → 19.4% → 10.6% → 7.2%`) while pruning `16–24` unsupported strokes per round and converging to crisp **~69-stroke** Japanese anime lineart (~11.9–14.6 s per warm `Animagine XL 4.0` round on RTX 5070).
- **Live Causal Intervention**: Pause after any round, drag any cubic Bézier control point, and run the next round — the $K$ futures re-branch directly around your manual edit.

<div align="center">
<img src="assets/esve_round3_preview.png" width="760" alt="ESVE v2 Stroke-Space Multi-Future Consensus Anime Lineart and Entropy Collapse Chart" />
</div>

---

## Verified Local Benchmarks (RTX 5070 Laptop GPU, 8 GB VRAM)

All metrics below are reproduced by [`experiments.py`](src/vector_line_lab/experiments.py) and stored in [`experiments_report.json`](experiments_report.json) (also viewable interactively inside the Web UI's **Hypotheses H1–H3 Lab** tab).

### H1: Fixing Non-Overlapping Stroke Width Collapse in Pure-PyTorch Differentiable Rendering
On a 256×256 non-overlapping tapered arch fitting test (300 Adam steps, CUDA):

| Method | Final IoU | Sharp MSE | Width MAE | Recovered `[w0..w3]` (GT: `[0.001, 0.022, 0.022, 0.001]`) | Runtime |
| --- | ---: | ---: | ---: | --- | ---: |
| Fixed-Smoothness Capsule SDF + Pure MSE | 2.6% | `0.018132` | `0.01100` | `[0.0005, 0.0005, 0.0005, 0.0005]` *(collapsed)* | 19,747 ms |
| **Multi-Scale Pyramid + Annealed AABB SDF + Logit** | **99.1%** | **`0.000005`** | **`0.00032`** | **`[0.00138, 0.02173, 0.02174, 0.00138]`** | **3,856 ms (5.1× faster)** |

### H2: Topology-First Pipeline vs. Random Differentiable Optimization & Naive Skeletonization
On a 512×512 deterministic anime benchmark containing tapered curves, X/T junctions, a 6 px chin gap, and solid black pupils:

| Method | Strokes | Fragmentation | Coarse-to-Fine ρ | Chamfer (px) | Fillable Regions | Solid Fills | Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline A: Random-Init Diff Curves (48) | 48 | 4.2% | -0.267 | 0.853 | 0 | 0 | 22,100 ms |
| Baseline B: Naive Centerline Skeleton | 29 | 13.8% | -0.082 | 0.717 | 2 | 0 | 139 ms |
| **Proposed C: Topology-First Pipeline** | **21 (-27.6%)** | **0.0%** | **-0.935** | 0.725 | **3** | **2** | **99 ms** |

### Model Quality Comparison (Same Prompt: *"anime catgirl with headphones"*, Seed 42)

| Backbone Model | Strokes | Cubic Segments | Chamfer Error | Vectorization Time |
| --- | ---: | ---: | ---: | ---: |
| `stabilityai/sd-turbo` (4 steps) | 357 | 685 | 2.209 px | 5,065 ms |
| **`cagliostrolab/animagine-xl-4.0` (18 steps)** | **174 (-51.3%)** | **321 (-53.1%)** | **1.447 px (-34.5%)** | **2,571 ms** |

---

## Quick Start

### Prerequisites
- Python 3.12 and [`uv`](https://docs.astral.sh/uv/)
- NVIDIA GPU (8 GB+ VRAM recommended; PyTorch CUDA 12.8) or CPU fallback
- [`ffmpeg`](https://ffmpeg.org/) on `PATH` *(optional, required for MP4/WebM video export)*

### Install & Run

```bash
git clone https://github.com/Uyen666/vector-line-lab.git
cd vector-line-lab

# Create .venv and install dependencies (including PyTorch cu128)
uv sync --python 3.12

# Start the interactive Web Studio (macOS / Linux)
PYTHONPATH=src uv run python -m vector_line_lab.server
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH="src"; uv run python -m vector_line_lab.server
```

Then open **`http://127.0.0.1:8765`** in your browser.

---

## Tests & Reproducing Experiments

```bash
# Run unit & hypothesis regression tests (includes MP4/WebM export validation)
PYTHONPATH=src uv run pytest -v

# Re-run H1/H2/H3 ablation benchmarks and regenerate experiments_report.json
PYTHONPATH=src uv run python -m vector_line_lab.experiments
```

---

## Project Structure

```text
vector-line-lab/
├── pyproject.toml
├── launch_vector_line_lab.ps1          # 1-click Windows launcher script
├── assets/
│   ├── demo_animagine_catgirl.gif      # Auto-playing 512x512 README hero preview
│   └── esve_round3_preview.png         # ESVE multi-future trial-and-error UI preview
├── demo_animagine_catgirl.mp4          # Real 768x768 H.264 4-stage output sample
├── experiments_report.json             # Verified local GPU benchmark results (H1-H3)
├── src/vector_line_lab/
│   ├── diff_renderer.py                # H1: Original fixed-tau vs Multi-scale Annealed AABB SDF
│   ├── evolution_engine.py             # ESVE: Multi-future consensus field & Darwinian stroke ledger
│   ├── vector_pipeline.py              # Topology-first variable-width Bezier pipeline & 4-stage layers
│   ├── text_to_lineart.py              # Animagine XL 4.0 + SD-Turbo multi-model GPU engine
│   ├── video_exporter.py               # Incremental 4-stage OpenCV + FFmpeg MP4/WebM exporter
│   ├── metrics.py                      # Stroke count, fragmentation, closure, Spearman rho, Chamfer, IoU
│   ├── experiments.py                  # Automated H1/H2/H3 ablation suite
│   └── server.py                       # FastAPI backend & static Web Studio server
├── web/
│   ├── index.html
│   ├── styles.css
│   └── app.js                          # 60 FPS progressive playback, live Bezier handle editor, flatting UI
└── tests/
    └── test_pipeline.py                # Pytest regression & hypothesis tests
```

---

## Roadmap & Known Limitations

- **Ultra-faint facial micro-strokes**: High-contrast `Ink` thresholding can occasionally drop 1 px faint gray nose/mouth marks generated by Animagine XL; switching the Web UI's extractor mode to **`XDoG`** recovers delicate lines.
- **Neural centerline upgrade**: Replacing morphological thinning with an ONNX neural UDF / Dual Contouring extractor (e.g., *Deep Sketch Vectorization* or *marked-lineart-vectorization*) is the next step for ultra-dense hair intersections.
- **Sub-pixel differentiable polish**: Integrating *Bézier Splatting* (`arXiv:2503.16424`) as an optional topology-locked refinement pass on top of Stage 2 curves.
