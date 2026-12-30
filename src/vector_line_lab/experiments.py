"""Controlled scientific validation suite for Hypotheses H1, H2, and H3.

Runs reproducible ablation benchmarks and saves verified JSON artifacts for the
Web research dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from .diff_renderer import optimize_random_curves_baseline, run_h1_experiment
from .metrics import evaluate_vectorization
from .text_to_lineart import encode_rgb_png_base64, generate_procedural_benchmark_lineart
from .vector_pipeline import PipelineConfig, clean_lineart_to_ink_mask, vectorize_lineart


def run_h2_ablation_experiment(device: str | None = None) -> dict[str, Any]:
    """Validate Hypothesis H2 on a deterministic 512x512 benchmark lineart.

    Compares three distinct pipelines on the identical target ink mask:
    - Baseline A: Random-initialized differentiable curve optimization (48 curves)
    - Baseline B: Naive centerline skeletonization (no solid separation, no spur
      pruning, no junction continuity, no gap closing, no coarse-to-fine order)
    - Proposed C: Full Topology-First Variable-Width Pipeline

    Args:
        device: Torch device for Baseline A.

    Returns:
        Structured comparison dictionary with metrics and SVG previews.
    """
    bench_rgb = generate_procedural_benchmark_lineart(size=512)
    ink_mask = clean_lineart_to_ink_mask(bench_rgb)

    # Baseline A: Random-init differentiable optimization
    rand_strokes, rand_ms = optimize_random_curves_baseline(
        torch.from_numpy(ink_mask.astype("float32")),
        num_curves=48,
        steps=120,
        render_size=128,
        device=device,
    )
    metrics_a = evaluate_vectorization(rand_strokes, [], ink_mask.astype("float32"), rand_ms)

    # Baseline B: Naive skeletonization (all topology enhancements OFF)
    naive_cfg = PipelineConfig(
        enable_solid_separation=False,
        enable_spur_pruning=False,
        enable_junction_continuity=False,
        enable_gap_closing=False,
        enable_coarse_to_fine_order=False,
        min_stroke_length_px=2.0,
    )
    res_b = vectorize_lineart(bench_rgb, config=naive_cfg, precomputed_ink_mask=ink_mask)

    # Proposed C: Full Topology-First pipeline (all enhancements ON)
    proposed_cfg = PipelineConfig()
    res_c = vectorize_lineart(bench_rgb, config=proposed_cfg, precomputed_ink_mask=ink_mask)

    return {
        "benchmark_image_b64": encode_rgb_png_base64(bench_rgb),
        "baseline_a_random_diff": {
            "name": "Baseline A: Random-Init Differentiable Curves",
            "metrics": metrics_a,
            "flatting_regions_count": 0,
        },
        "baseline_b_naive_skeleton": {
            "name": "Baseline B: Naive Centerline Skeleton",
            "metrics": res_b["metrics"],
            "flatting_regions_count": len(res_b["flatting_regions"]),
            "svg_envelope": res_b["svg_envelope"],
        },
        "proposed_c_topology_first": {
            "name": "Proposed C: Topology-First Variable-Width Pipeline",
            "metrics": res_c["metrics"],
            "flatting_regions_count": len(res_c["flatting_regions"]),
            "svg_envelope": res_c["svg_envelope"],
            "svg_centerline": res_c["svg_centerline"],
        },
    }


def run_all_experiments(output_path: Path | None = None) -> dict[str, Any]:
    """Run H1 and H2/H3 experiments and optionally persist the JSON report."""
    h1 = run_h1_experiment(steps=300, size=256)
    h2 = run_h2_ablation_experiment()

    report = {
        "h1_differentiable_renderer": h1,
        "h2_topology_ablation": h2,
        "summary": {
            "h1_verified": bool(
                (not h1["turn4_original"]["converged"]) and h1["proposed_fix"]["converged"]
            )
            or (h1["proposed_fix"]["final_iou"] > h1["turn4_original"]["final_iou"] + 0.2),
            "h2_stroke_reduction_pct": round(
                (
                    1.0
                    - h2["proposed_c_topology_first"]["metrics"]["stroke_count"]
                    / max(h2["baseline_b_naive_skeleton"]["metrics"]["stroke_count"], 1)
                )
                * 100.0,
                1,
            ),
            "h2_closure_gain_pct": round(
                (
                    h2["proposed_c_topology_first"]["metrics"]["endpoint_closure_rate"]
                    - h2["baseline_b_naive_skeleton"]["metrics"]["endpoint_closure_rate"]
                )
                * 100.0,
                1,
            ),
            "h3_flatting_regions_proposed": h2["proposed_c_topology_first"]["flatting_regions_count"],
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    out = root / "experiments_report.json"
    rep = run_all_experiments(out)
    print("=== H1: Differentiable Renderer Validation ===")
    print("Turn 4 Original:", rep["h1_differentiable_renderer"]["turn4_original"]["final_iou"],
          "widths:", rep["h1_differentiable_renderer"]["turn4_original"]["final_widths"])
    print("Proposed Fix:   ", rep["h1_differentiable_renderer"]["proposed_fix"]["final_iou"],
          "widths:", rep["h1_differentiable_renderer"]["proposed_fix"]["final_widths"])
    print("\n=== H2/H3: Topology-First Ablation ===")
    for k in ("baseline_a_random_diff", "baseline_b_naive_skeleton", "proposed_c_topology_first"):
        print(rep["h2_topology_ablation"][k]["name"], "=>", rep["h2_topology_ablation"][k]["metrics"])
    print("\nSummary:", rep["summary"])
    print(f"Saved report to {out}")
