"""Unit tests and MRE verification for VectorLineLab hypotheses H1, H2, and H3."""

from __future__ import annotations

import pytest

from vector_line_lab.diff_renderer import run_h1_experiment
from vector_line_lab.text_to_lineart import (
    generate_procedural_benchmark_lineart,
    normalize_prompt_to_lineart,
)
from vector_line_lab.vector_pipeline import PipelineConfig, clean_lineart_to_ink_mask, vectorize_lineart
from vector_line_lab.video_exporter import render_process_video_bytes


def test_bilingual_prompt_normalization() -> None:
    """Chinese prompts map into English Danbooru/lineart prompts for Animagine XL & SD-Turbo."""
    subj, pos_xl, neg_xl = normalize_prompt_to_lineart(
        "戴著耳機的貓娘頭像", style="anime", model_key="animagine-xl-4.0"
    )
    assert "cat girl" in subj.lower()
    assert "headphones" in subj.lower()
    assert "lineart" in pos_xl.lower()
    assert "shading" in neg_xl.lower()

    _, pos_turbo, _ = normalize_prompt_to_lineart(
        "戴著耳機的貓娘頭像", style="anime", model_key="sd-turbo"
    )
    assert "line art" in pos_turbo.lower()


def test_video_exporter_mp4_and_webm() -> None:
    """Video exporter produces valid MP4 (H.264) and WebM (VP9) containers."""
    bench = generate_procedural_benchmark_lineart(size=512)
    vec = vectorize_lineart(bench)

    mp4_bytes, mp4_mime = render_process_video_bytes(
        strokes=vec["strokes"],
        construction_guides=vec["construction_guides"],
        rough_strokes=vec["rough_strokes"],
        solid_fills=vec["solid_fills"],
        video_format="mp4",
        size=384,
        fps=15,
        duration_sec=2.0,
    )
    assert mp4_mime == "video/mp4"
    assert len(mp4_bytes) > 5000
    assert b"ftyp" in mp4_bytes[:32]

    webm_bytes, webm_mime = render_process_video_bytes(
        strokes=vec["strokes"],
        construction_guides=vec["construction_guides"],
        rough_strokes=vec["rough_strokes"],
        solid_fills=vec["solid_fills"],
        video_format="webm",
        size=384,
        fps=15,
        duration_sec=2.0,
    )
    assert webm_mime == "video/webm"
    assert len(webm_bytes) > 3000
    assert webm_bytes[:4] == b"\x1a\x45\xdf\xa3"


def test_h1_multiscale_fix_beats_turn4_original() -> None:
    """H1: Multi-scale pyramid + annealed SDF beats Turn 4 fixed-smoothness MSE."""
    res = run_h1_experiment(steps=160, size=128)
    orig = res["turn4_original"]
    fixed = res["proposed_fix"]
    # Proposed fix should converge dramatically better than Turn 4 original
    assert fixed["final_iou"] > orig["final_iou"] + 0.35
    assert fixed["final_iou"] >= 0.70
    assert fixed["width_mae"] < orig["width_mae"]


def test_h2_topology_first_reduces_fragments_and_improves_closure() -> None:
    """H2 & H3: Topology-First pipeline separates solid fills, cuts fragments, and closes gaps."""
    bench = generate_procedural_benchmark_lineart(size=512)
    ink = clean_lineart_to_ink_mask(bench)

    naive = vectorize_lineart(
        bench,
        config=PipelineConfig(
            enable_solid_separation=False,
            enable_spur_pruning=False,
            enable_junction_continuity=False,
            enable_gap_closing=False,
            enable_coarse_to_fine_order=False,
            min_stroke_length_px=2.0,
        ),
        precomputed_ink_mask=ink,
    )
    proposed = vectorize_lineart(bench, config=PipelineConfig(), precomputed_ink_mask=ink)

    assert proposed["metrics"]["solid_fill_count"] >= 2  # Two solid pupils separated
    assert proposed["metrics"]["stroke_count"] < naive["metrics"]["stroke_count"]
    assert proposed["metrics"]["fragmentation_ratio"] < naive["metrics"]["fragmentation_ratio"]
    assert proposed["metrics"]["mean_arc_length_px"] > naive["metrics"]["mean_arc_length_px"]
    assert proposed["metrics"]["coarse_to_fine_spearman"] < -0.5
    assert len(proposed["flatting_regions"]) >= len(naive["flatting_regions"])
    assert len(proposed["flatting_regions"]) >= 3
    assert len(proposed["construction_guides"]) >= 4
    assert len(proposed["rough_strokes"]) >= 5
    assert "<svg" in proposed["svg_envelope"]
    assert "<svg" in proposed["svg_centerline"]
    assert "stage-1-construction-guides" in proposed["svg_layered"]
    assert "stage-2-rough-draft" in proposed["svg_layered"]
    assert "data-widths=" in proposed["svg_centerline"]
