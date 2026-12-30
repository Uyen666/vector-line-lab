"""ESVE: Evolutionary Stochastic Vector Equilibrium engine (v2 — Stroke-Space Consensus).

Fixes pixel-averaging blob smearing by separating *geometric sharpness* from
*epistemic uncertainty*:
1. Sharp Anchor Extraction + Multi-Future Stroke-Space Consensus:
   In each round, samples K parallel stochastic futures conditioned on the
   current crisp vector canvas. Clean, razor-sharp cubic Bezier strokes are
   extracted directly from the primary sharp ink mask (zero Gaussian blob
   smearing!), then every stroke is scored in *stroke space* against the
   K-future Monte Carlo Consensus Field mu(x,y) and Uncertainty Field U(x,y).
2. Deduplicated Darwinian Stroke Ledger:
   Reconciles previous strokes against refined candidates via Chamfer matching
   with spatial non-maximum suppression (preventing double/triple stacked lines),
   explicitly logging BORN, MUTATED, SURVIVED, EXPLORE, and ERASED actions.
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

# Round schedule: coarse structural sketch -> trial-and-error refinement -> fine details -> crisp lock-in
ROUND_SCHEDULE: dict[int, dict[str, Any]] = {
    1: {
        "name": "Round 1 · 空白多未來分岔起稿",
        "strength": 1.0,
        "consensus_blur_px": 5.0,
        "commit_score_thresh": 0.42,
        "max_strokes": 65,
        "min_arc_px": 18.0,
        "erase_support_thresh": 0.28,
        "max_width_px": 2.4,
    },
    2: {
        "name": "Round 2 · 試錯擦除與五官演化",
        "strength": 0.66,
        "consensus_blur_px": 3.5,
        "commit_score_thresh": 0.46,
        "max_strokes": 135,
        "min_arc_px": 11.0,
        "erase_support_thresh": 0.34,
        "max_width_px": 2.8,
    },
    3: {
        "name": "Round 3 · 細節分支與筆壓塑形",
        "strength": 0.44,
        "consensus_blur_px": 2.4,
        "commit_score_thresh": 0.48,
        "max_strokes": 210,
        "min_arc_px": 7.0,
        "erase_support_thresh": 0.36,
        "max_width_px": 3.2,
    },
    4: {
        "name": "Round 4 · 高共識鎖定完稿",
        "strength": 0.28,
        "consensus_blur_px": 2.8,
        "commit_score_thresh": 0.28,
        "max_strokes": 280,
        "min_arc_px": 4.0,
        "erase_support_thresh": 0.34,
        "max_width_px": 3.4,
    },
}


def _clamp_stroke_widths(strokes: list[dict[str, Any]], max_radius_px: float, size: int) -> None:
    """Keep stroke radii within crisp anime pen range so lines never bloat."""
    max_norm = max_radius_px / float(max(size, 1))
    min_norm = 0.65 / float(max(size, 1))
    for s in strokes:
        for seg in s["segments"]:
            if "widths" in seg:
                seg["widths"] = [
                    round(float(np.clip(w, min_norm, max_norm)), 6) for w in seg["widths"]
                ]
        s["centerline_d"] = build_centerline_path(s, size, size)
        s["envelope_d"] = build_tapered_envelope_path(s, size, size)


def rasterize_canvas_for_conditioning(
    strokes: list[dict[str, Any]],
    solid_fills: list[list[list[float]]],
    size: int = 640,
    ghost_opacity: float = 0.25,
) -> np.ndarray:
    """Rasterize current active vector strokes as crisp thin ink for Img2Img conditioning.

    Uses delicate anime line weights (capped at <= 2.4 px thickness) so iterative
    Img2Img rounds never bloat strokes into muddy black blobs.

    Args:
        strokes: Current active vector strokes.
        solid_fills: Current solid fill polygons.
        size: Output square canvas resolution.
        ghost_opacity: Subtle gray ink weight for exploratory ghost strokes.

    Returns:
        RGB uint8 image ``(size, size, 3)`` on pure white background.
    """
    canvas = np.full((size, size), 255.0, dtype=np.float32)
    scale = np.array([size, size], dtype=np.float32)

    for poly in solid_fills:
        pts = (np.asarray(poly, dtype=np.float32) * scale).round().astype(np.int32)
        if len(pts) >= 3:
            mask = np.zeros((size, size), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 255)
            canvas = np.where(mask > 0, 22.0, canvas)

    for s in strokes:
        status = s.get("status", "COMMITTED")
        if status == "ERASED":
            continue
        is_ghost = status == "EXPLORE"
        ink_val = int(round(255.0 * (1.0 - ghost_opacity))) if is_ghost else 20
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
                else np.full((16,), 1.1, dtype=np.float32)
            )
            for j in range(len(pts) - 1):
                a = (int(round(float(pts[j, 0]))), int(round(float(pts[j, 1]))))
                b = (int(round(float(pts[j + 1, 0]))), int(round(float(pts[j + 1, 1]))))
                # Cap conditioning line thickness so Img2Img stays crisp across rounds
                raw_t = float(radii[j] + radii[j + 1])
                thick = 1 if is_ghost else max(1, min(3, int(round(raw_t))))
                cv2.line(layer, a, b, ink_val, thickness=thick, lineType=cv2.LINE_AA)
        canvas = np.minimum(canvas, layer.astype(np.float32))

    gray = np.clip(canvas, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def compute_multi_future_fields(
    future_ink_masks: list[np.ndarray],
    blur_sigma: float = 2.5,
) -> dict[str, Any]:
    """Compute Monte Carlo Consensus Field and Epistemic Uncertainty Field across K futures.

    Uses spatial tolerance blurring ONLY for scoring stroke agreement and measuring
    epistemic disagreement—never directly rasterizing blurred blobs as strokes.

    Args:
        future_ink_masks: List of K crisp binary ink masks ``(H, W)`` (1 = ink).
        blur_sigma: Spatial tolerance sigma (px) for cross-future agreement scoring.

    Returns:
        Dict containing ``consensus_map``, ``uncertainty_map``, ``mean_uncertainty``,
        and ``agreement_ratio``.
    """
    if not future_ink_masks:
        raise ValueError("future_ink_masks must be non-empty")

    soft_stack: list[np.ndarray] = []
    for m in future_ink_masks:
        mf = (m > 0.5).astype(np.float32)
        if blur_sigma > 0.0:
            # Dilate slightly then smooth so thin 1-2px strokes have clean tolerance halos
            k = max(3, int(round(blur_sigma * 1.6)) | 1)
            dil = cv2.dilate(mf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            blurred = cv2.GaussianBlur(dil, (0, 0), sigmaX=max(0.8, blur_sigma * 0.6))
            soft_stack.append(np.clip(blurred, 0.0, 1.0))
        else:
            soft_stack.append(mf)

    arr_soft = np.stack(soft_stack, axis=0)  # (K, H, W)
    consensus = arr_soft.mean(axis=0)
    uncertainty = np.clip(arr_soft.std(axis=0) * 2.0, 0.0, 1.0)

    active = (consensus > 0.18) | (uncertainty > 0.28)
    mean_unc = float(uncertainty[active].mean()) if active.any() else 0.0
    strong_agree = float(((consensus >= 0.65) & active).sum()) / max(float(active.sum()), 1.0)

    return {
        "consensus_map": consensus,
        "uncertainty_map": uncertainty,
        "mean_uncertainty": round(mean_unc, 4),
        "agreement_ratio": round(strong_agree, 4),
    }


def render_uncertainty_heatmap_b64(
    uncertainty_map: np.ndarray,
    consensus_map: np.ndarray,
) -> str:
    """Render a delicate lavender/cyan epistemic uncertainty aura overlay as PNG."""
    h, w = uncertainty_map.shape
    canvas = np.full((h, w, 3), 255, dtype=np.float32)

    u = np.clip(uncertainty_map, 0.0, 1.0)
    u_glow = cv2.GaussianBlur(u, (0, 0), sigmaX=2.5)
    u_vis = np.clip(u_glow * 1.15, 0.0, 1.0)

    # Subtle pastel violet halo ONLY where futures disagree (keeps white canvas clean!)
    canvas[:, :, 0] = np.clip(255.0 - 55.0 * u_vis, 0, 255)
    canvas[:, :, 1] = np.clip(255.0 - 135.0 * u_vis, 0, 255)
    canvas[:, :, 2] = np.clip(255.0 - 15.0 * u_vis, 0, 255)
    return encode_rgb_png_base64(canvas.astype(np.uint8))


def _stroke_sample_cloud(
    stroke: dict[str, Any], width: int, height: int, samples_per_seg: int = 10
) -> np.ndarray:
    """Sample a stroke into a 2D pixel point cloud for Chamfer matching & scoring."""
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
    """Measure average value of a 2D field along a stroke's sampled points."""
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
    erase_support_thresh: float = 0.32,
    match_radius_px: float = 16.0,
) -> dict[str, Any]:
    """Reconcile previous strokes against new crisp candidates with spatial deduplication.

    Prevents double/triple overlapping lines by checking spatial coverage of new
    strokes before allowing an unmatched old stroke to survive independently.

    Args:
        prev_strokes: Active strokes from previous round (may contain user edits).
        new_consensus_strokes: Crisp high-consensus strokes extracted in current round.
        exploratory_strokes: Tentative thin pencil strokes in uncertain zones.
        consensus_map: ``(H, W)`` float consensus map.
        uncertainty_map: ``(H, W)`` float uncertainty map.
        round_idx: Current round index (1..4).
        erase_support_thresh: Minimum consensus score to avoid erasure.
        match_radius_px: Maximum symmetric Chamfer distance for lineage matching.

    Returns:
        Dict with ``active_strokes``, ``erased_strokes``, ``counts``, and ``actions_log``.
    """
    h, w = consensus_map.shape
    prev_active = [s for s in prev_strokes if s.get("status") != "ERASED"]

    prev_clouds = [_stroke_sample_cloud(s, w, h) for s in prev_active]
    new_clouds = [_stroke_sample_cloud(s, w, h) for s in new_consensus_strokes]
    new_trees = [cKDTree(c) for c in new_clouds]

    # Combined cloud of ALL new strokes for overlap/duplicate prevention
    combined_new_tree = cKDTree(np.vstack(new_clouds)) if new_clouds else None

    matched_new_indices: set[int] = set()
    active_out: list[dict[str, Any]] = []
    erased_out: list[dict[str, Any]] = []
    actions_log: list[str] = []
    counts = {"born": 0, "mutated": 0, "survived": 0, "erased": 0, "explore": 0}

    # 1. Reconcile every previous stroke
    for pi, ps in enumerate(prev_active):
        p_cloud = prev_clouds[pi]
        c_score = _stroke_field_score(p_cloud, consensus_map)
        u_score = _stroke_field_score(p_cloud, uncertainty_map)

        # Match to closest new stroke by symmetric Chamfer distance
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
            ns["id"] = ps.get("id", ns["id"])
            ns["birth_round"] = ps.get("birth_round", max(1, round_idx - 1))
            ns["age"] = int(ps.get("age", 1)) + 1
            ns["status"] = "MUTATED"
            ns["consensus_score"] = round(_stroke_field_score(new_clouds[best_ni], consensus_map), 3)
            ns["uncertainty_score"] = round(_stroke_field_score(new_clouds[best_ni], uncertainty_map), 3)
            active_out.append(ns)
            counts["mutated"] += 1
            continue

        # Check if this old stroke is already superseded (covered within 7px) by newer crisp lines
        already_replaced = False
        if combined_new_tree is not None:
            d_cov, _ = combined_new_tree.query(p_cloud, k=1)
            if float((d_cov < 7.0).mean()) > 0.55:
                already_replaced = True

        if (not already_replaced) and c_score >= erase_support_thresh + 0.16 and ps.get("status") != "EXPLORE":
            # Only keep genuinely non-overlapping high-consensus strokes (e.g., user manual edits!)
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
            # Explicit trial-and-error erasure (superseded or lost consensus)
            pruned = dict(ps)
            pruned["status"] = "ERASED"
            pruned["erased_round"] = round_idx
            pruned["consensus_score"] = round(c_score, 3)
            pruned["centerline_d"] = build_centerline_path(pruned, w, h)
            erased_out.append(pruned)
            counts["erased"] += 1

    # 2. Add newly discovered crisp high-consensus strokes (BORN / COMMITTED)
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

    # 3. Add thin exploratory ghost strokes in uncertain regions (Rounds 1-3 only)
    if round_idx < 4:
        for ei, es in enumerate(exploratory_strokes[:28]):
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

    if counts["erased"] > 0:
        actions_log.append(f"✕ 擦除 {counts['erased']} 筆低共識／被取代舊線（自我修正）")
    if counts["mutated"] > 0:
        actions_log.append(f"↻ 演進精修 {counts['mutated']} 筆既有曲線")
    if counts["survived"] > 0:
        actions_log.append(f"✓ 鎖定保留 {counts['survived']} 筆穩定結構線")
    if counts["born"] > 0:
        actions_log.append(f"+ 新增 {counts['born']} 筆高共識清線")
    if counts["explore"] > 0:
        actions_log.append(f"? 標記 {counts['explore']} 筆猶豫探索草稿（待下輪裁決）")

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
    model_key: str = "animagine-xl-4.0",
    style: str = "anime",
    base_seed: int = 42,
    num_futures: int = 2,
    clean_mode: str = "ink",
) -> dict[str, Any]:
    """Execute one causal round of ESVE using crisp Stroke-Space Consensus Filtering.

    Unlike pixel-averaging (which blurs shifted drawings into thick blobs), this
    extracts razor-sharp cubic Bezier strokes from the anchor future and filters
    them in *stroke space* against the K-future Monte Carlo Consensus Field.

    Args:
        engine: Shared local GPU text-to-lineart engine.
        prompt: User text prompt.
        round_idx: Round index ``1..4``.
        prev_strokes: Active strokes from previous round (may include user edits).
        prev_solid_fills: Solid fill polygons from previous round.
        model_key: Backbone model (``'animagine-xl-4.0'`` recommended, or ``'sd-turbo'``).
        style: Style preset.
        base_seed: Base RNG seed.
        num_futures: Number of parallel Monte Carlo futures K (2..4).
        clean_mode: Ink extraction mode.

    Returns:
        Round snapshot with crisp strokes, erased strokes, heatmap, and K future thumbs.
    """
    r_idx = max(1, min(int(round_idx), 4))
    sched = ROUND_SCHEDULE[r_idx]
    prev_s = prev_strokes or []
    prev_f = prev_solid_fills or []
    k_count = max(2, min(int(num_futures), 4))

    t0 = time.perf_counter()
    use_img2img = (r_idx > 1) and (len(prev_s) > 0)
    cond_size = 640 if model_key == "animagine-xl-4.0" else 512
    cond_rgb = (
        rasterize_canvas_for_conditioning(prev_s, prev_f, size=cond_size)
        if use_img2img
        else None
    )

    future_cleaned: list[np.ndarray] = []
    future_masks: list[np.ndarray] = []
    future_thumbs_b64: list[str] = []
    total_gen_ms = 0.0
    model_id = model_key

    if model_key == "animagine-xl-4.0":
        # Fast yet crisp Animagine XL 4.0 schedule (Rounds 2-4 only run steps*strength!)
        step_override = {1: 12, 2: 14, 3: 16, 4: 18}[r_idx]
    else:
        step_override = {1: 3, 2: 4, 3: 4, 4: 4}[r_idx]

    for k in range(k_count):
        # Round 1 uses same anchor seed for k=0 and nearby seeds for k>=1 to sample local variations
        f_seed = int(base_seed) + (0 if (r_idx == 1 and k == 0) else (r_idx * 101 + k * 17))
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
        future_cleaned.append(cleaned)
        future_masks.append(clean_lineart_to_ink_mask(cleaned))
        thumb = cv2.resize(cleaned, (192, 192), interpolation=cv2.INTER_AREA)
        future_thumbs_b64.append(encode_rgb_png_base64(thumb))

    # 1. Compute Multi-Future Monte Carlo Consensus & Epistemic Uncertainty Fields
    fields = compute_multi_future_fields(
        future_masks, blur_sigma=float(sched["consensus_blur_px"])
    )
    consensus_map = fields["consensus_map"]
    uncertainty_map = fields["uncertainty_map"]
    h, w = consensus_map.shape

    # 2. Vectorize the SHARP primary future (ZERO pixel-averaging blob smearing!)
    # Pick the future with highest agreement with the overall consensus field as anchor
    anchor_idx = int(
        np.argmax([float((m * consensus_map).sum()) / max(float(m.sum()), 1.0) for m in future_masks])
    )
    vec_cfg = PipelineConfig(
        max_stroke_radius_px=7.5,
        min_stroke_length_px=float(sched["min_arc_px"]),
        gap_close_radius_px=12.0 if r_idx >= 3 else 7.0,
        fit_tolerance_px=2.2 if r_idx == 1 else 1.5,
        enable_solid_separation=(r_idx >= 2),
    )
    vec_anchor = vectorize_lineart(
        future_cleaned[anchor_idx],
        config=vec_cfg,
        precomputed_ink_mask=future_masks[anchor_idx],
    )
    all_sharp_strokes = vec_anchor["strokes"]
    _clamp_stroke_widths(all_sharp_strokes, max_radius_px=float(sched["max_width_px"]), size=w)

    # 3. STROKE-SPACE CONSENSUS FILTERING:
    # Split sharp strokes into High-Consensus Committed Ink vs Uncertain Exploratory Ghost Strokes!
    committed_cands: list[dict[str, Any]] = []
    explore_cands: list[dict[str, Any]] = []
    commit_thresh = float(sched["commit_score_thresh"])

    for s in all_sharp_strokes:
        cloud = _stroke_sample_cloud(s, w, h)
        c_score = _stroke_field_score(cloud, consensus_map)
        u_score = _stroke_field_score(cloud, uncertainty_map)
        # In Round 1, deliberately promote only strong structural Tier-1/2 strokes as committed
        # and keep secondary / diverging lines as exploratory pencil drafts!
        if r_idx == 1:
            if (s["tier"] == 1 and c_score >= commit_thresh * 0.85) or (c_score >= commit_thresh + 0.12):
                committed_cands.append(s)
            elif len(explore_cands) < 28:
                explore_cands.append(s)
        elif r_idx < 4:
            if c_score >= commit_thresh or (s["tier"] == 1 and c_score >= commit_thresh - 0.08):
                committed_cands.append(s)
            elif u_score >= 0.25 and len(explore_cands) < 28:
                explore_cands.append(s)
        else:
            # Round 4 final lock-in: keep all crisp anime strokes supported by consensus
            if c_score >= commit_thresh - 0.08 or s["tier"] in (1, 2):
                committed_cands.append(s)

    # Ensure Round 1 always has a coherent structural skeleton
    if not committed_cands and all_sharp_strokes:
        committed_cands = all_sharp_strokes[: min(30, len(all_sharp_strokes))]

    committed_cands = committed_cands[: int(sched["max_strokes"])]

    # 4. Darwinian Stroke Ledger Reconciliation (with spatial deduplication)
    reconciled = darwinian_stroke_reconcile(
        prev_strokes=prev_s,
        new_consensus_strokes=committed_cands,
        exploratory_strokes=explore_cands,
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
        "solid_fills": vec_anchor["solid_fills"],
        "construction_guides": vec_anchor["construction_guides"],
        "rough_strokes": vec_anchor["rough_strokes"],
        "flatting_regions": vec_anchor["flatting_regions"],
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
