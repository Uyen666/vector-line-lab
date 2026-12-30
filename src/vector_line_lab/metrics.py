"""Quantitative evaluation metrics for vector lineart topology and fidelity."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr


def sample_cubic_bezier(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    num_samples: int = 16,
) -> np.ndarray:
    """Sample a 2D cubic Bezier curve uniformly in parameter t.

    Args:
        p0: Start point ``(2,)``.
        p1: First control point ``(2,)``.
        p2: Second control point ``(2,)``.
        p3: End point ``(2,)``.
        num_samples: Number of sample points.

    Returns:
        Array of sampled points of shape ``(num_samples, 2)``.
    """
    t = np.linspace(0.0, 1.0, num_samples, dtype=np.float32)[:, None]
    omt = 1.0 - t
    return (
        (omt**3) * p0
        + 3.0 * (omt**2) * t * p1
        + 3.0 * omt * (t**2) * p2
        + (t**3) * p3
    )


def sample_cubic_width(widths: list[float] | np.ndarray, num_samples: int = 16) -> np.ndarray:
    """Evaluate 1D cubic Bernstein width curve ``W(t)``."""
    w = np.asarray(widths, dtype=np.float32)
    t = np.linspace(0.0, 1.0, num_samples, dtype=np.float32)
    omt = 1.0 - t
    return (
        (omt**3) * w[0]
        + 3.0 * (omt**2) * t * w[1]
        + 3.0 * omt * (t**2) * w[2]
        + (t**3) * w[3]
    )


def stroke_arc_length_px(stroke: dict[str, Any], width: int, height: int) -> float:
    """Compute approximate arc length in pixels for a multi-segment stroke."""
    scale = np.array([width, height], dtype=np.float32)
    total = 0.0
    for seg in stroke["segments"]:
        pts = sample_cubic_bezier(
            np.array(seg["p0"], dtype=np.float32) * scale,
            np.array(seg["p1"], dtype=np.float32) * scale,
            np.array(seg["p2"], dtype=np.float32) * scale,
            np.array(seg["p3"], dtype=np.float32) * scale,
            num_samples=12,
        )
        diffs = np.diff(pts, axis=0)
        total += float(np.linalg.norm(diffs, axis=-1).sum())
    return total


def rasterize_strokes_for_eval(
    strokes: list[dict[str, Any]],
    solid_fills: list[list[list[float]]],
    width: int,
    height: int,
) -> np.ndarray:
    """Rasterize variable-width Bezier strokes and solid fills into a binary ink mask.

    Args:
        strokes: Normalized stroke dictionaries with cubic segments and widths.
        solid_fills: Normalized polygon contours for solid fill blobs.
        width: Target width in pixels.
        height: Target height in pixels.

    Returns:
        Binary float32 ink mask ``(H, W)`` where 1.0 is ink and 0.0 is background.
    """
    canvas = np.zeros((height, width), dtype=np.uint8)
    scale = np.array([width, height], dtype=np.float32)
    diag = float(max(width, height))

    for poly in solid_fills:
        pts = (np.asarray(poly, dtype=np.float32) * scale).round().astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(canvas, [pts], 255)

    for stroke in strokes:
        for seg in stroke["segments"]:
            pts = sample_cubic_bezier(
                np.array(seg["p0"], dtype=np.float32) * scale,
                np.array(seg["p1"], dtype=np.float32) * scale,
                np.array(seg["p2"], dtype=np.float32) * scale,
                np.array(seg["p3"], dtype=np.float32) * scale,
                num_samples=18,
            )
            radii = sample_cubic_width(seg["widths"], num_samples=18) * diag
            for j in range(len(pts) - 1):
                p_a = (int(round(pts[j, 0])), int(round(pts[j, 1])))
                p_b = (int(round(pts[j + 1, 0])), int(round(pts[j + 1, 1])))
                thick = max(1, int(round(float(radii[j] + radii[j + 1]))))
                cv2.line(canvas, p_a, p_b, 255, thickness=thick, lineType=cv2.LINE_AA)

    return (canvas > 96).astype(np.float32)


def compute_chamfer_distance_px(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute symmetric Chamfer distance in pixels between two binary ink masks."""
    pts_a = np.argwhere(mask_a > 0.5)
    pts_b = np.argwhere(mask_b > 0.5)
    if len(pts_a) == 0 or len(pts_b) == 0:
        return float(math.hypot(mask_a.shape[0], mask_a.shape[1]))

    # Subsample deterministically if very dense to keep evaluation fast
    max_pts = 8000
    if len(pts_a) > max_pts:
        pts_a = pts_a[np.linspace(0, len(pts_a) - 1, max_pts, dtype=int)]
    if len(pts_b) > max_pts:
        pts_b = pts_b[np.linspace(0, len(pts_b) - 1, max_pts, dtype=int)]

    tree_a = cKDTree(pts_a)
    tree_b = cKDTree(pts_b)
    d_ab, _ = tree_b.query(pts_a, k=1)
    d_ba, _ = tree_a.query(pts_b, k=1)
    return float(0.5 * (d_ab.mean() + d_ba.mean()))


def compute_endpoint_closure_rate(
    strokes: list[dict[str, Any]],
    width: int,
    height: int,
    snap_threshold_px: float = 4.5,
    solid_fills: list[list[list[float]]] | None = None,
) -> float:
    """Compute fraction of stroke endpoints that meet another stroke or solid fill.

    A higher rate indicates better paint-bucket fill readiness without leaks.
    """
    if not strokes:
        return 0.0

    scale = np.array([width, height], dtype=np.float32)
    all_sample_pts: list[np.ndarray] = []
    sample_owners: list[int] = []
    endpoints: list[tuple[np.ndarray, int]] = []

    for idx, stroke in enumerate(strokes):
        segs = stroke["segments"]
        if not segs:
            continue
        p_start = np.array(segs[0]["p0"], dtype=np.float32) * scale
        p_end = np.array(segs[-1]["p3"], dtype=np.float32) * scale
        endpoints.append((p_start, idx))
        endpoints.append((p_end, idx))

        for seg in segs:
            pts = sample_cubic_bezier(
                np.array(seg["p0"], dtype=np.float32) * scale,
                np.array(seg["p1"], dtype=np.float32) * scale,
                np.array(seg["p2"], dtype=np.float32) * scale,
                np.array(seg["p3"], dtype=np.float32) * scale,
                num_samples=10,
            )
            all_sample_pts.append(pts)
            sample_owners.extend([idx] * len(pts))

    # Include densely sampled solid-fill boundaries as valid closure barriers (owner = -1)
    if solid_fills:
        for poly in solid_fills:
            p_arr = np.asarray(poly, dtype=np.float32) * scale
            if len(p_arr) >= 3:
                for k in range(len(p_arr)):
                    a = p_arr[k]
                    b = p_arr[(k + 1) % len(p_arr)]
                    steps = max(2, int(np.linalg.norm(b - a) / 2.0))
                    seg_pts = np.linspace(a, b, steps, dtype=np.float32)
                    all_sample_pts.append(seg_pts)
                    sample_owners.extend([-1] * len(seg_pts))

    if not endpoints or not all_sample_pts:
        return 0.0

    cloud = np.vstack(all_sample_pts)
    owners = np.asarray(sample_owners)
    tree = cKDTree(cloud)

    closed_count = 0
    for ep, owner in endpoints:
        stroke = strokes[owner]
        if stroke.get("is_closed"):
            closed_count += 1
            continue
        p_s = np.array(stroke["segments"][0]["p0"], dtype=np.float32) * scale
        p_e = np.array(stroke["segments"][-1]["p3"], dtype=np.float32) * scale
        if float(np.linalg.norm(p_s - p_e)) <= snap_threshold_px:
            closed_count += 1
            continue

        idxs = tree.query_ball_point(ep, r=snap_threshold_px)
        if any(owners[j] != owner for j in idxs):
            closed_count += 1

    return float(closed_count / len(endpoints))


def evaluate_vectorization(
    strokes: list[dict[str, Any]],
    solid_fills: list[list[list[float]]],
    target_ink_mask: np.ndarray,
    elapsed_ms: float = 0.0,
) -> dict[str, Any]:
    """Evaluate fidelity, topology cleanliness, and coarse-to-fine ordering.

    Args:
        strokes: Vector stroke list.
        solid_fills: Solid-fill contour polygons.
        target_ink_mask: Ground-truth binary ink mask ``(H, W)`` (1 = ink).
        elapsed_ms: Pipeline latency in milliseconds.

    Returns:
        Dictionary of quantitative metrics.
    """
    h, w = target_ink_mask.shape
    diag = math.hypot(w, h)
    frag_thresh = 0.02 * diag  # 2% of canvas diagonal

    lengths = [stroke_arc_length_px(s, w, h) for s in strokes]
    seg_count = sum(len(s["segments"]) for s in strokes)
    n_strokes = len(strokes)

    mean_len = float(np.mean(lengths)) if lengths else 0.0
    frag_ratio = (
        float(sum(1 for l in lengths if l < frag_thresh) / n_strokes)
        if n_strokes > 0
        else 1.0
    )
    closure_rate = compute_endpoint_closure_rate(
        strokes, w, h, snap_threshold_px=4.5, solid_fills=solid_fills
    )

    # Coarse-to-fine Spearman correlation (negative = longer strokes drawn earlier)
    if n_strokes >= 4 and np.std(lengths) > 1e-6:
        rho, _ = spearmanr(np.arange(n_strokes), lengths)
        c2f_spearman = float(rho) if not math.isnan(rho) else 0.0
    else:
        c2f_spearman = 0.0

    recon_mask = rasterize_strokes_for_eval(strokes, solid_fills, w, h)
    inter = float(((recon_mask > 0.5) & (target_ink_mask > 0.5)).sum())
    union = float(((recon_mask > 0.5) | (target_ink_mask > 0.5)).sum())
    iou = inter / max(union, 1.0)
    chamfer = compute_chamfer_distance_px(recon_mask, target_ink_mask)

    return {
        "stroke_count": n_strokes,
        "bezier_segment_count": seg_count,
        "solid_fill_count": len(solid_fills),
        "mean_arc_length_px": round(mean_len, 2),
        "fragmentation_ratio": round(frag_ratio, 4),
        "endpoint_closure_rate": round(closure_rate, 4),
        "coarse_to_fine_spearman": round(c2f_spearman, 4),
        "ink_iou": round(iou, 4),
        "chamfer_distance_px": round(chamfer, 3),
        "latency_ms": round(elapsed_ms, 1),
    }
