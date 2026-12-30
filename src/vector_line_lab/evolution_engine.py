"""ESVE: Evolutionary Stochastic Vector Equilibrium engine.

A novel trial-and-error vector drawing mechanism from a blank canvas:
1. Multi-Future Monte Carlo Consensus & Epistemic Uncertainty Field:
   In each round, samples K parallel stochastic futures conditioned on the
   *current* vector canvas (or blank canvas in Round 1), separating pixels where
   all futures agree (Consensus Field -> promoted to ink) from regions where
   futures diverge (Epistemic Uncertainty Field -> exploratory ghost strokes).
2. Geometric Darwinian Stroke Ledger:
   Maintains persistent stroke identities across rounds via Chamfer distance
   matching, explicitly logging BORN, MUTATED (refined), COMMITTED (locked),
   and ERASED (pruned due to lost multi-future consensus) actions.
3. True Causal Intervention:
   Users can pause after any round, drag cubic Bezier control points on the
   live canvas, and run the next round conditioned directly on their edits.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .metrics import sample_cubic_bezier, sample_cubic_width
from .text_to_lineart import LocalTextToLineartEngine, encode_rgb_png_base64
from .vector_pipeline import (
    PipelineConfig,
    build_centerline_path,
    build_tapered_envelope_path,
    clean_lineart_to_ink_mask,
    vectorize_lineart,
)

# Round schedule: coarse exploration -> mid structural trial & error -> refinement -> lock-in
ROUND_SCHEDULE: dict[int, dict[str, Any]] = {
    1: {
        "name": "Round 1 · 空白多未來分岔起稿",
        "strength": 1.0,
        "blur_sigma": 2.4,
        "consensus_thresh": 0.42,
        "max_strokes": 42,
        "min_arc_px": 22.0,
        "erase_support_thresh": 0.20,
    },
    2: {
        "name": "Round 2 · 試錯擦除與五官演化",
        "strength": 0.76,
        "blur_sigma": 1.2,
        "consensus_thresh": 0.48,
        "max_strokes": 110,
        "min_arc_px": 14.0,
        "erase_support_thresh": 0.28,
    },
    3: {
        "name": "Round 3 · 細節分支與筆壓塑形",
        "strength": 0.56,
        "blur_sigma": 0.5,
        "consensus_thresh": 0.50,
        "max_strokes": 210,
        "min_arc_px": 8.0,
        "erase_support_thresh": 0.30,
    },
    4: {
        "name": "Round 4 · 高共識鎖定完稿",
        "strength": 0.38,
        "blur_sigma": 0.0,
        "consensus_thresh": 0.46,
        "max_strokes": 360,
        "min_arc_px": 5.0,
        "erase_support_thresh": 0.26,
    },
}


def rasterize_canvas_for_conditioning(
    strokes: list[dict[str, Any]],
    solid_fills: list[list[list[float]]],
    size: int = 512,
    ghost_opacity: float = 0.38,
) -> np.ndarray:
    """Rasterize current active vector strokes onto a white RGB canvas for Img2Img conditioning.

    Committed/survived strokes render in crisp dark ink; exploratory ghost strokes
    render in softer gray so the diffusion model feels free to revise or discard them.

    Args:
        strokes: Current active vector strokes (each may have ``status``).
        solid_fills: Current solid fill polygons.
        size: Output square canvas resolution.
        ghost_opacity: Darkness weight for exploratory strokes.

    Returns:
        RGB uint8 image ``(size, size, 3)`` on white background.
    """
    canvas = np.full((size, size), 255.0, dtype=np.float32)
    scale = np.array([size, size], dtype=np.float32)

    for poly in solid_fills:
        pts = (np.asarray(poly, dtype=np.float32) * scale).round().astype(np.int32)
        if len(pts) >= 3:
            mask = np.zeros((size, size), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 255)
            canvas = np.where(mask > 0, 20.0, canvas)

    for s in strokes:
        status = s.get("status", "COMMITTED")
        if status == "ERASED":
            continue
        is_ghost = status == "EXPLORE"
        ink_val = int(round(255.0 * (1.0 - ghost_opacity))) if is_ghost else 18
        layer = np.full((size, size), 255, dtype=np.uint8)
        for seg in s["segments"]:
            pts = sample_cubic_bezier(
                np.array(seg["p0"], dtype=np.float32) * scale,
                np.array(seg["p1"], dtype=np.float32) * scale,
                np.array(seg["p2"], dtype=np.float32) * scale,
                np.array(seg["p3"], dtype=np.float32) * scale,
                num_samples=16,
            )
            radii = (
                sample_cubic_width(seg["widths"], num_samples=16) * float(size)
                if "widths" in seg
                else np.full((16,), 1.6, dtype=np.float32)
            )
            for j in range(len(pts) - 1):
                a = (int(round(float(pts[j, 0]))), int(round(float(pts[j, 1]))))
                b = (int(round(float(pts[j + 1, 0]))), int(round(float(pts[j + 1, 1]))))
                thick = max(1, int(round(float(radii[j] + radii[j + 1]))))
                cv2.line(layer, a, b, ink_val, thickness=thick, lineType=cv2.LINE_AA)
        canvas = np.minimum(canvas, layer.astype(np.float32))

    gray = np.clip(canvas, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def compute_multi_future_fields(
    future_ink_masks: list[np.ndarray],
    blur_sigma: float = 1.0,
) -> dict[str, Any]:
    """Compute Monte Carlo Consensus Field and Epistemic Uncertainty Field across K futures.

    Args:
        future_ink_masks: List of K binary float/uint8 ink masks ``(H, W)`` (1 = ink).
        blur_sigma: Spatial tolerance sigma (px) for cross-future geometric consensus.

    Returns:
        Dict with ``consensus_map`` ``[0,1]``, ``uncertainty_map`` ``[0,1]``,
        ``binary_consensus``, ``uncertainty_zone``, ``mean_uncertainty``, and
        ``agreement_ratio``.
    """
    if not future_ink_masks:
        raise ValueError("future_ink_masks must be non-empty")

    soft_stack: list[np.ndarray] = []
    raw_stack: list[np.ndarray] = []
    for m in future_ink_masks:
        mf = (m > 0.5).astype(np.float32)
        raw_stack.append(mf)
        if blur_sigma > 0.0:
            blurred = cv2.GaussianBlur(mf, (0, 0), sigmaX=blur_sigma)
            # Re-normalize peak so 1-px strokes keep full strength after tolerance blur
            peak = max(float(blurred.max()), 1e-4)
            soft_stack.append(np.clip(blurred / min(peak, 0.75), 0.0, 1.0))
        else:
            soft_stack.append(mf)

    arr_soft = np.stack(soft_stack, axis=0)  # (K, H, W)
    arr_raw = np.stack(raw_stack, axis=0)

    # Mean consensus & epistemic std across the K parallel imagined futures
    consensus = arr_soft.mean(axis=0)
    # Standard deviation normalized to [0, 1] (max std of Bernoulli in [0,1] is 0.5)
    uncertainty = np.clip(arr_soft.std(axis=0) * 2.0, 0.0, 1.0)

    # Compute scalar epistemic uncertainty specifically over active ink support
    active = (consensus > 0.15) | (uncertainty > 0.25)
    mean_unc = float(uncertainty[active].mean()) if active.any() else 0.0
    strong_agree = float(((consensus >= 0.60) & active).sum()) / max(float(active.sum()), 1.0)

    return {
        "consensus_map": consensus,
        "uncertainty_map": uncertainty,
        "raw_mean": arr_raw.mean(axis=0),
        "mean_uncertainty": round(mean_unc, 4),
        "agreement_ratio": round(strong_agree, 4),
    }


def render_uncertainty_heatmap_b64(
    uncertainty_map: np.ndarray,
    consensus_map: np.ndarray,
) -> str:
    """Render an RGBA/RGB glowing epistemic uncertainty heatmap overlay as base64 PNG.

    Cyan/violet glow marks regions where the K parallel futures disagree (AI hesitation),
    while emerald tint marks high-consensus locked zones.
    """
    h, w = uncertainty_map.shape
    canvas = np.full((h, w, 3), 255, dtype=np.float32)

    # Magenta-violet glow for epistemic hesitation (disagreement across futures)
    u = np.clip(uncertainty_map, 0.0, 1.0)
    c = np.clip(consensus_map, 0.0, 1.0)

    # Smooth glow for visual clarity
    u_glow = cv2.GaussianBlur(u, (0, 0), sigmaX=3.0)
    u_vis = np.clip(u_glow * 1.45, 0.0, 1.0)

    # White -> electric magenta/purple where hesitant, soft cyan where consensual
    canvas[:, :, 0] = np.clip(255.0 - 95.0 * u_vis - 140.0 * c * (1.0 - u_vis), 0, 255)
    canvas[:, :, 1] = np.clip(255.0 - 185.0 * u_vis - 30.0 * c * (1.0 - u_vis), 0, 255)
    canvas[:, :, 2] = np.clip(255.0 - 30.0 * u_vis - 10.0 * c * (1.0 - u_vis), 0, 255)

    return encode_rgb_png_base64(canvas.astype(np.uint8))


def _stroke_sample_cloud(stroke: dict[str, Any], width: int, height: int, samples_per_seg: int = 10) -> np.ndarray:
    """Sample a stroke into a 2D pixel point cloud for Chamfer matching & consensus scoring."""
    scale = np.array([width, height], dtype=np.float32)
    pts_all: list[np.ndarray] = []
    for seg in stroke["segments"]:
        pts_all.append(
            sample_cubic_bezier(
                np.array(seg["p0"], dtype=np.float32) * scale,
                np.array(seg["p1"], dtype=np.float32) * scale,
                np.array(seg["p2"], dtype=np.float32) * scale,
                np.array(seg["p3"], dtype=np.float32) * scale,
                num_samples=samples_per_seg,
            )
        )
    return np.vstack(pts_all) if pts_all else np.zeros((1, 2), dtype=np.float32)


def _stroke_field_score(pts: np.ndarray, field: np.ndarray) -> float:
    """Measure average value of a 2D field along a stroke's sampled pixel points."""
    h, w = field.shape
    xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return float(field[ys, xs].mean())


def darwinian_stroke_reconcile(
    prev_strokes: list[dict[str, Any]],
    new_consensus_strokes: list[dict[str, Any]],
    exploratory_strokes: list[dict[str, Any]],
    consensus_map: np.ndarray,
    uncertainty_map: np.ndarray,
    round_idx: int,
    erase_support_thresh: float = 0.26,
    match_radius_px: float = 14.0,
) -> dict[str, Any]:
    """Reconcile previous canvas strokes against new round candidates via Darwinian ledger.

    Every previous stroke is evaluated against the new Multi-Future Consensus Field:
    - If matched geometrically to a refined new stroke -> ``MUTATED`` (inherits persistent ID,
      morphs to refined cubic geometry, increments age).
    - If still strongly supported by consensus -> ``SURVIVED`` (kept locked).
    - If consensus dropped below ``erase_support_thresh`` -> ``ERASED`` (explicit trial-and-error
      pruning recorded for visualization and metrics).
    Unmatched new consensus strokes become ``BORN``, and high-uncertainty strokes become ``EXPLORE``.

    Args:
        prev_strokes: Active strokes from previous round (may contain user manual edits).
        new_consensus_strokes: Newly vectorized high-consensus strokes from current round.
        exploratory_strokes: Tentative ghost strokes extracted from high-uncertainty regions.
        consensus_map: ``(H, W)`` float consensus map.
        uncertainty_map: ``(H, W)`` float uncertainty map.
        round_idx: Current round number (1..4).
        erase_support_thresh: Minimum consensus score required for an old stroke to survive.
        match_radius_px: Maximum mean Chamfer distance to consider two strokes the same identity.

    Returns:
        Dict with ``active_strokes``, ``erased_strokes``, ``actions_log``, and counts.
    """
    h, w = consensus_map.shape
    prev_active = [s for s in prev_strokes if s.get("status") != "ERASED"]

    prev_clouds = [_stroke_sample_cloud(s, w, h) for s in prev_active]
    new_clouds = [_stroke_sample_cloud(s, w, h) for s in new_consensus_strokes]
    new_trees = [cKDTree(c) for c in new_clouds]

    matched_new_indices: set[int] = set()
    active_out: list[dict[str, Any]] = []
    erased_out: list[dict[str, Any]] = []
    actions_log: list[str] = []

    counts = {"born": 0, "mutated": 0, "survived": 0, "erased": 0, "explore": 0}

    # 1. Evaluate every existing stroke from previous round
    for pi, ps in enumerate(prev_active):
        p_cloud = prev_clouds[pi]
        c_score = _stroke_field_score(p_cloud, consensus_map)
        u_score = _stroke_field_score(p_cloud, uncertainty_map)

        # Find best matching new stroke by symmetric Chamfer distance
        best_ni = -1
        best_dist = match_radius_px
        p_tree = cKDTree(p_cloud)
        for ni, n_tree in enumerate(new_trees):
            if ni in matched_new_indices:
                continue
            d1, _ = n_tree.query(p_cloud, k=1)
            d2, _ = p_tree.query(new_clouds[ni], k=1)
            chamfer = 0.5 * (float(d1.mean()) + float(d2.mean()))
            if chamfer < best_dist:
                best_dist = chamfer
                best_ni = ni

        if best_ni >= 0:
            matched_new_indices.add(best_ni)
            ns = dict(new_consensus_strokes[best_ni])
            ns["id"] = ps.get("id", ns["id"])  # Preserve Darwinian stroke lineage ID!
            ns["birth_round"] = ps.get("birth_round", max(1, round_idx - 1))
            ns["age"] = int(ps.get("age", 1)) + 1
            ns["status"] = "MUTATED"
            ns["consensus_score"] = round(_stroke_field_score(new_clouds[best_ni], consensus_map), 3)
            ns["uncertainty_score"] = round(_stroke_field_score(new_clouds[best_ni], uncertainty_map), 3)
            active_out.append(ns)
            counts["mutated"] += 1
        elif c_score >= erase_support_thresh + 0.14:
            # High consensus survivor (especially preserves user-edited strokes supported by futures)
            kept = dict(ps)
            kept["age"] = int(ps.get("age", 1)) + 1
            kept["status"] = "SURVIVED"
            kept["consensus_score"] = round(c_score, 3)
            kept["uncertainty_score"] = round(u_score, 3)
            kept["centerline_d"] = build_centerline_path(kept, w, h)
            kept["envelope_d"] = build_tapered_envelope_path(kept, w, h)
            active_out.append(kept)
            counts["survived"] += 1
        else:
            # Trial-and-error self-correction: prune stroke whose multi-future consensus collapsed!
            pruned = dict(ps)
            pruned["status"] = "ERASED"
            pruned["erased_round"] = round_idx
            pruned["consensus_score"] = round(c_score, 3)
            pruned["centerline_d"] = build_centerline_path(pruned, w, h)
            erased_out.append(pruned)
            counts["erased"] += 1

    # 2. Add newly discovered high-consensus strokes (BORN)
    next_num = len(prev_strokes) + len(erased_out) + 1
    for ni, ns in enumerate(new_consensus_strokes):
        if ni in matched_new_indices:
            continue
        item = dict(ns)
        item["id"] = f"e_r{round_idx}_{next_num:03d}"
        next_num += 1
        item["birth_round"] = round_idx
        item["age"] = 1
        item["status"] = "BORN" if round_idx < 4 else "COMMITTED"
        item["consensus_score"] = round(_stroke_field_score(new_clouds[ni], consensus_map), 3)
        item["uncertainty_score"] = round(_stroke_field_score(new_clouds[ni], uncertainty_map), 3)
        active_out.append(item)
        counts["born"] += 1

    # 3. Add tentative exploratory ghost strokes in high-uncertainty regions (Rounds 1-3 only)
    if round_idx < 4:
        for ei, es in enumerate(exploratory_strokes[:24]):
            e_cloud = _stroke_sample_cloud(es, w, h)
            item = dict(es)
            item["id"] = f"ghost_r{round_idx}_{ei:02d}"
            item["birth_round"] = round_idx
            item["age"] = 1
            item["status"] = "EXPLORE"
            item["consensus_score"] = round(_stroke_field_score(e_cloud, consensus_map), 3)
            item["uncertainty_score"] = round(_stroke_field_score(e_cloud, uncertainty_map), 3)
            active_out.append(item)
            counts["explore"] += 1

    # Build human-readable trial-and-error log
    if counts["erased"] > 0:
        actions_log.append(f"✕ 擦除 {counts['erased']} 筆低共識舊線（自我修正）")
    if counts["mutated"] > 0:
        actions_log.append(f"↻ 演進精修 {counts['mutated']} 筆既有曲線")
    if counts["survived"] > 0:
        actions_log.append(f"✓ 鎖定保留 {counts['survived']} 筆穩定結構線")
    if counts["born"] > 0:
        actions_log.append(f"+ 新增 {counts['born']} 筆高共識線稿")
    if counts["explore"] > 0:
        actions_log.append(f"? 標記 {counts['explore']} 筆高分岔探索草稿（待下輪驗證）")

    return {
        "active_strokes": active_out,
        "erased_strokes": erased_out,
        "counts": counts,
        "actions_log": actions_log,
    }


def run_evolution_round(
    engine: LocalTextToLineartEngine,
    prompt: str,
    round_idx: int,
    prev_strokes: list[dict[str, Any]] | None = None,
    prev_solid_fills: list[list[list[float]]] | None = None,
    model_key: str = "sd-turbo",
    style: str = "anime",
    base_seed: int = 42,
    num_futures: int = 3,
    clean_mode: str = "ink",
) -> dict[str, Any]:
    """Execute one causal round of Evolutionary Stochastic Vector Equilibrium (ESVE).

    Args:
        engine: Shared local GPU text-to-lineart engine.
        prompt: User text prompt.
        round_idx: Round index ``1..4`` (Round 1 starts from a completely blank canvas).
        prev_strokes: Active strokes from previous round (may include user manual drags).
        prev_solid_fills: Solid fill polygons from previous round.
        model_key: Diffusion backbone (``'sd-turbo'`` for fast K=3, or ``'animagine-xl-4.0'``).
        style: Lineart style preset.
        base_seed: Base RNG seed (each future uses ``base_seed + round*101 + k*17``).
        num_futures: Number of parallel Monte Carlo futures K (2..4).
        clean_mode: Ink extraction mode.

    Returns:
        Complete round snapshot containing active strokes, erased strokes,
        epistemic uncertainty heatmap, K future thumbnails, and Darwinian metrics.
    """
    r_idx = max(1, min(int(round_idx), 4))
    sched = ROUND_SCHEDULE[r_idx]
    prev_s = prev_strokes or []
    prev_f = prev_solid_fills or []
    k_count = max(2, min(int(num_futures), 4))

    t0 = time.perf_counter()
    # Condition on current vector canvas (Round 1 starts from blank if prev_s is empty)
    use_img2img = (r_idx > 1) and (len(prev_s) > 0)
    cond_rgb = rasterize_canvas_for_conditioning(prev_s, prev_f, size=512) if use_img2img else None

    future_masks: list[np.ndarray] = []
    future_thumbs_b64: list[str] = []
    total_gen_ms = 0.0
    model_id = model_key

    # Fewer steps in early coarse rounds for speed & natural coarse-to-fine emergence
    step_override = None
    if model_key == "animagine-xl-4.0":
        step_override = {1: 12, 2: 14, 3: 16, 4: 18}[r_idx]
    else:
        step_override = {1: 2, 2: 4, 3: 4, 4: 4}[r_idx]

    for k in range(k_count):
        f_seed = int(base_seed) + r_idx * 101 + k * 17
        if not use_img2img:
            out = engine.generate(
                prompt=prompt,
                style=style,
                seed=f_seed,
                steps=step_override,
                clean_mode=clean_mode,
                model_key=model_key,
            )
        else:
            assert cond_rgb is not None
            out = engine.generate_img2img(
                init_rgb=cond_rgb,
                prompt=prompt,
                strength=float(sched["strength"]),
                style=style,
                seed=f_seed,
                steps=step_override,
                clean_mode=clean_mode,
                model_key=model_key,
            )
        total_gen_ms += float(out["generation_ms"])
        model_id = out["model_id"]
        cleaned = out["cleaned_rgb"]
        mask = clean_lineart_to_ink_mask(cleaned)
        future_masks.append(mask)
        # Compact 192px thumbnail of each parallel imagined future
        thumb = cv2.resize(cleaned, (192, 192), interpolation=cv2.INTER_AREA)
        future_thumbs_b64.append(encode_rgb_png_base64(thumb))

    # Compute Monte Carlo Consensus & Epistemic Uncertainty fields
    fields = compute_multi_future_fields(future_masks, blur_sigma=float(sched["blur_sigma"]))
    consensus_map = fields["consensus_map"]
    uncertainty_map = fields["uncertainty_map"]
    h, w = consensus_map.shape

    # Vectorize high-consensus ink regions
    consensus_bin = (consensus_map >= float(sched["consensus_thresh"])).astype(np.uint8)
    # Fallback if strict consensus is too sparse in Round 1
    if consensus_bin.sum() < 120:
        consensus_bin = (consensus_map >= 0.25).astype(np.uint8)

    vec_cfg = PipelineConfig(
        min_stroke_length_px=float(sched["min_arc_px"]),
        gap_close_radius_px=12.0 if r_idx >= 3 else 6.0,
        fit_tolerance_px=2.4 if r_idx == 1 else 1.6,
        enable_solid_separation=(r_idx >= 3),
    )
    dummy_rgb = cv2.cvtColor(np.where(consensus_bin > 0, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    vec_cons = vectorize_lineart(dummy_rgb, config=vec_cfg, precomputed_ink_mask=consensus_bin)
    cand_strokes = vec_cons["strokes"][: int(sched["max_strokes"])]

    # Extract exploratory ghost strokes exclusively from high-uncertainty disagreement regions
    explore_strokes: list[dict[str, Any]] = []
    if r_idx < 4:
        unc_bin = ((uncertainty_map >= 0.45) & (consensus_bin == 0)).astype(np.uint8)
        if unc_bin.sum() >= 80:
            unc_cfg = PipelineConfig(
                min_stroke_length_px=18.0,
                enable_solid_separation=False,
                enable_gap_closing=False,
                fit_tolerance_px=3.0,
            )
            unc_rgb = cv2.cvtColor(np.where(unc_bin > 0, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
            vec_unc = vectorize_lineart(unc_rgb, config=unc_cfg, precomputed_ink_mask=unc_bin)
            explore_strokes = vec_unc["strokes"][:24]

    # Darwinian reconciliation against previous round's strokes
    reconciled = darwinian_stroke_reconcile(
        prev_strokes=prev_s,
        new_consensus_strokes=cand_strokes,
        exploratory_strokes=explore_strokes,
        consensus_map=consensus_map,
        uncertainty_map=uncertainty_map,
        round_idx=r_idx,
        erase_support_thresh=float(sched["erase_support_thresh"]),
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    heatmap_b64 = render_uncertainty_heatmap_b64(uncertainty_map, consensus_map)

    return {
        "round": r_idx,
        "round_name": sched["name"],
        "strength": sched["strength"],
        "num_futures": k_count,
        "model_key": model_key,
        "model_id": model_id,
        "width": w,
        "height": h,
        "active_strokes": reconciled["active_strokes"],
        "erased_strokes": reconciled["erased_strokes"],
        "solid_fills": vec_cons["solid_fills"],
        "construction_guides": vec_cons["construction_guides"],
        "rough_strokes": vec_cons["rough_strokes"],
        "flatting_regions": vec_cons["flatting_regions"],
        "counts": reconciled["counts"],
        "actions_log": reconciled["actions_log"],
        "epistemic": {
            "mean_uncertainty": fields["mean_uncertainty"],
            "agreement_ratio": fields["agreement_ratio"],
            "total_active": len(reconciled["active_strokes"]),
            "total_erased": len(reconciled["erased_strokes"]),
            "generation_ms": round(total_gen_ms, 1),
            "round_total_ms": round(elapsed_ms, 1),
        },
        "uncertainty_heatmap_b64": heatmap_b64,
        "future_thumbs_b64": future_thumbs_b64,
        "conditioned_canvas_b64": encode_rgb_png_base64(cond_rgb) if cond_rgb is not None else None,
    }
