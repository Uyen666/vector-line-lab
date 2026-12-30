"""Topology-First Variable-Width Cubic Bezier Vectorization Pipeline.

Implements:
- Stage 0: Ink extraction & solid-fill separation (prevents black hair/pupil collapse)
- Stage 1: Skeletonization & super-node planar graph extraction
- Stage 2: Spur pruning, X/T-junction tangent continuity tracing, tangent-guided
  endpoint gap closing, cusp-preserving variable-width cubic Bezier fitting
- Stage 4: Dual-track SVG export (Editable Centerline SVG & Tapered Envelope SVG)
  plus enclosed flatting region extraction for paint-bucket fill verification.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .metrics import evaluate_vectorization, sample_cubic_bezier, sample_cubic_width


@dataclass
class PipelineConfig:
    """Configuration parameters for the vectorization pipeline."""

    max_stroke_radius_px: float = 9.0
    spur_prune_px: float = 9.0
    junction_max_angle_deg: float = 48.0
    gap_close_radius_px: float = 12.0
    gap_close_max_angle_deg: float = 55.0
    cusp_angle_deg: float = 54.0
    fit_tolerance_px: float = 1.6
    min_stroke_length_px: float = 5.0
    enable_solid_separation: bool = True
    enable_junction_continuity: bool = True
    enable_gap_closing: bool = True
    enable_spur_pruning: bool = True
    enable_coarse_to_fine_order: bool = True


def clean_lineart_to_ink_mask(image_rgb: np.ndarray) -> np.ndarray:
    """Extract a crisp binary ink mask from a grayscale or RGB lineart image.

    Handles subtle paper gradients or soft gray anti-aliasing produced by
    diffusion models while retaining fine strokes.

    Args:
        image_rgb: ``(H, W, 3)`` or ``(H, W)`` uint8 image.

    Returns:
        Binary uint8 ink mask ``(H, W)`` with values in ``{0, 1}`` (1 = ink).
    """
    if image_rgb.ndim == 3:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = image_rgb.copy()

    # Estimate local illumination background using morphological closing
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=15.0)
    norm = np.clip((gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 255.0, 0, 255).astype(np.uint8)

    # Combine adaptive threshold with global Otsu/darkness guard so solid black fills stay solid
    adap = cv2.adaptiveThreshold(
        norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 19, 10
    )
    dark = (gray < 175).astype(np.uint8) * 255
    very_dark = (gray < 90).astype(np.uint8) * 255
    ink = cv2.bitwise_or(cv2.bitwise_and(adap, dark), very_dark)

    # Remove tiny isolated 1-2px speckles
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    cleaned = np.zeros_like(ink)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= 6:
            cleaned[labels == lbl] = 255

    return (cleaned > 0).astype(np.uint8)


def separate_solid_fills(
    ink_mask: np.ndarray, max_stroke_radius_px: float
) -> tuple[np.ndarray, np.ndarray, list[list[list[float]]]]:
    """Separate thick solid-black fill regions from single-spine strokes.

    Args:
        ink_mask: Binary ``(H, W)`` ink mask (1 = ink).
        max_stroke_radius_px: Regions whose EDT exceeds this radius are treated
            as solid fills rather than strokes.

    Returns:
        Tuple of ``(stroke_mask, edt_map, solid_fill_polygons_normalized)``.
    """
    h, w = ink_mask.shape
    edt = distance_transform_edt(ink_mask > 0).astype(np.float32)

    core = (edt > max_stroke_radius_px).astype(np.uint8)
    if core.sum() == 0:
        return ink_mask.copy(), edt, []

    # Reconstruct full solid region by dilating core back inside ink_mask
    k_size = int(max(3, round(max_stroke_radius_px * 2.1))) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    solid_mask = cv2.bitwise_and(cv2.dilate(core, kernel), ink_mask)

    # Extract clean simplified polygons for solid fills
    contours, _ = cv2.findContours(
        (solid_mask * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    solid_polys: list[list[list[float]]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < (math.pi * max_stroke_radius_px * max_stroke_radius_px * 0.5):
            continue
        approx = cv2.approxPolyDP(cnt, epsilon=1.5, closed=True)
        pts = [[float(p[0][0]) / w, float(p[0][1]) / h] for p in approx]
        if len(pts) >= 3:
            solid_polys.append(pts)

    # Keep a thin rim so adjacent strokes cleanly attach to solid fill edges
    eroded_solid = cv2.erode(solid_mask, np.ones((3, 3), np.uint8), iterations=1)
    stroke_mask = np.where((ink_mask > 0) & (eroded_solid == 0), 1, 0).astype(np.uint8)
    return stroke_mask, edt, solid_polys


def _extract_raw_chains(skel: np.ndarray) -> tuple[list[np.ndarray], dict[int, tuple[float, float]]]:
    """Trace 1-pixel skeleton into node-to-node polylines with super-node junction clustering.

    Args:
        skel: Binary ``(H, W)`` 1-pixel skeleton array.

    Returns:
        Tuple of ``(list of (M, 2) xy polylines, junction_id -> centroid xy)``.
    """
    h, w = skel.shape
    ys, xs = np.where(skel > 0)
    if len(xs) == 0:
        return [], {}

    pixel_set = set(zip(xs.tolist(), ys.tolist()))
    neighbors_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for x, y in pixel_set:
        nbrs = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nb = (x + dx, y + dy)
                if nb in pixel_set:
                    nbrs.append(nb)
        neighbors_map[(x, y)] = nbrs

    # Cluster adjacent junction pixels (deg >= 3) into super-nodes
    junction_pixels = {p for p, nbrs in neighbors_map.items() if len(nbrs) >= 3}
    pixel_to_junc: dict[tuple[int, int], int] = {}
    junc_centroids: dict[int, tuple[float, float]] = {}
    visited_j: set[tuple[int, int]] = set()
    j_id = 0
    for jp in junction_pixels:
        if jp in visited_j:
            continue
        stack = [jp]
        cluster = []
        visited_j.add(jp)
        while stack:
            cur = stack.pop()
            cluster.append(cur)
            for nb in neighbors_map[cur]:
                if nb in junction_pixels and nb not in visited_j:
                    visited_j.add(nb)
                    stack.append(nb)
        cx = float(np.mean([p[0] for p in cluster]))
        cy = float(np.mean([p[1] for p in cluster]))
        junc_centroids[j_id] = (cx, cy)
        for p in cluster:
            pixel_to_junc[p] = j_id
        j_id += 1

    # Nodes are endpoints (deg == 1) or junction super-nodes
    endpoints = {p for p, nbrs in neighbors_map.items() if len(nbrs) == 1}
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    chains: list[np.ndarray] = []

    def mark_edge(a: tuple[int, int], b: tuple[int, int]) -> None:
        visited_edges.add((a, b))
        visited_edges.add((b, a))

    # Trace starting from every endpoint and every junction pixel leaving the junction
    start_seeds: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for ep in endpoints:
        for nb in neighbors_map[ep]:
            start_seeds.append((ep, nb))
    for jp in junction_pixels:
        for nb in neighbors_map[jp]:
            if nb not in junction_pixels:
                start_seeds.append((jp, nb))

    for start, nxt in start_seeds:
        if (start, nxt) in visited_edges:
            continue
        mark_edge(start, nxt)
        path: list[tuple[float, float]] = []
        if start in pixel_to_junc:
            path.append(junc_centroids[pixel_to_junc[start]])
        else:
            path.append((float(start[0]), float(start[1])))

        prev = start
        cur = nxt
        while True:
            if cur in pixel_to_junc:
                path.append(junc_centroids[pixel_to_junc[cur]])
                break
            path.append((float(cur[0]), float(cur[1])))
            if cur in endpoints:
                break
            # Advance along degree-2 chain
            candidates = [nb for nb in neighbors_map[cur] if nb != prev]
            if not candidates:
                break
            nxt_p = candidates[0]
            if (cur, nxt_p) in visited_edges:
                if nxt_p in pixel_to_junc:
                    path.append(junc_centroids[pixel_to_junc[nxt_p]])
                break
            mark_edge(cur, nxt_p)
            prev, cur = cur, nxt_p

        if len(path) >= 2:
            chains.append(np.asarray(path, dtype=np.float32))

    # Trace pure closed loops (all pixels deg == 2, no junctions/endpoints)
    for p, nbrs in neighbors_map.items():
        if len(nbrs) != 2 or p in pixel_to_junc:
            continue
        for nb in nbrs:
            if (p, nb) in visited_edges:
                continue
            mark_edge(p, nb)
            loop: list[tuple[float, float]] = [(float(p[0]), float(p[1]))]
            prev, cur = p, nb
            while cur != p:
                loop.append((float(cur[0]), float(cur[1])))
                cands = [n for n in neighbors_map[cur] if n != prev]
                if not cands:
                    break
                nxt_p = cands[0]
                if (cur, nxt_p) in visited_edges:
                    break
                mark_edge(cur, nxt_p)
                prev, cur = cur, nxt_p
            loop.append((float(p[0]), float(p[1])))
            if len(loop) >= 4:
                chains.append(np.asarray(loop, dtype=np.float32))

    return chains, junc_centroids


def _polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=-1).sum())


def _end_tangent(pts: np.ndarray, at_start: bool, lookback: int = 7) -> np.ndarray:
    """Compute unit outward tangent vector at the start or end of a polyline."""
    if len(pts) < 2:
        return np.array([1.0, 0.0], dtype=np.float32)
    k = min(lookback, len(pts) - 1)
    vec = (pts[0] - pts[k]) if at_start else (pts[-1] - pts[-1 - k])
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        vec = (pts[0] - pts[1]) if at_start else (pts[-1] - pts[-2])
        norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-6)


def _prune_spurs_and_merge_junctions(
    chains: list[np.ndarray],
    cfg: PipelineConfig,
) -> list[np.ndarray]:
    """Prune short thinning spurs and merge aligned branches across junctions."""
    if not chains:
        return []

    # Build endpoint lookup by rounded key (0.5px precision)
    def pt_key(pt: np.ndarray) -> tuple[int, int]:
        return (int(round(float(pt[0]) * 2)), int(round(float(pt[1]) * 2)))

    working = [c.copy() for c in chains]

    # Step 1: Iterative spur pruning (removes short dead-end branches attached to junctions)
    if cfg.enable_spur_pruning:
        for _ in range(2):
            key_counts: dict[tuple[int, int], int] = {}
            for c in working:
                if np.linalg.norm(c[0] - c[-1]) < 1.5 and len(c) > 4:
                    continue
                for end_pt in (c[0], c[-1]):
                    k = pt_key(end_pt)
                    key_counts[k] = key_counts.get(k, 0) + 1

            kept: list[np.ndarray] = []
            for c in working:
                length = _polyline_length(c)
                is_loop = np.linalg.norm(c[0] - c[-1]) < 1.5 and len(c) > 4
                if not is_loop and length < cfg.spur_prune_px:
                    d0 = key_counts.get(pt_key(c[0]), 0)
                    d1 = key_counts.get(pt_key(c[-1]), 0)
                    # Prune if it's a spur (one end free, other at junction) or tiny isolated speck
                    if (d0 == 1 and d1 >= 3) or (d1 == 1 and d0 >= 3) or (d0 == 1 and d1 == 1 and length < cfg.min_stroke_length_px):
                        continue
                kept.append(c)
            working = kept

    # Step 2: Junction tangent continuity merging (batch-merge non-conflicting pairs per pass)
    if not cfg.enable_junction_continuity:
        return working

    cos_thresh = math.cos(math.radians(cfg.junction_max_angle_deg))
    for _ in range(16):
        vertex_map: dict[tuple[int, int], list[tuple[int, bool]]] = {}
        for idx, c in enumerate(working):
            is_loop = np.linalg.norm(c[0] - c[-1]) < 1.5 and len(c) > 4
            if is_loop:
                continue
            vertex_map.setdefault(pt_key(c[0]), []).append((idx, True))
            vertex_map.setdefault(pt_key(c[-1]), []).append((idx, False))

        # Collect all candidate pairs across junctions sorted by alignment score descending
        candidates: list[tuple[float, tuple[int, bool], tuple[int, bool]]] = []
        for inc in vertex_map.values():
            if len(inc) < 2:
                continue
            tangents = [_end_tangent(working[idx_i], at_start=s_i) for idx_i, s_i in inc]
            for a_i in range(len(inc)):
                idx_a, start_a = inc[a_i]
                ta = tangents[a_i]
                for b_i in range(a_i + 1, len(inc)):
                    idx_b, start_b = inc[b_i]
                    if idx_a == idx_b:
                        continue
                    align = float(-np.dot(ta, tangents[b_i]))
                    if len(inc) == 2:
                        align = max(align, cos_thresh + 0.05)
                    if align >= cos_thresh:
                        candidates.append((align, (idx_a, start_a), (idx_b, start_b)))

        if not candidates:
            break

        candidates.sort(key=lambda item: -item[0])
        used_chains: set[int] = set()
        new_chains: list[np.ndarray] = []
        merged_any = False

        for _, (ia, sa), (ib, sb) in candidates:
            if ia in used_chains or ib in used_chains:
                continue
            used_chains.add(ia)
            used_chains.add(ib)
            ca = working[ia][::-1] if sa else working[ia]
            cb = working[ib] if sb else working[ib][::-1]
            new_chains.append(np.vstack([ca, cb[1:]]))
            merged_any = True

        if not merged_any:
            break

        remaining = [c for idx, c in enumerate(working) if idx not in used_chains]
        working = remaining + new_chains

    return working


def _close_endpoint_gaps(chains: list[np.ndarray], cfg: PipelineConfig) -> list[np.ndarray]:
    """Extend open endpoints along their outward tangent to snap nearby gaps.

    Handles both T-junction snapping (extending an open end onto a nearby curve)
    and V-corner endpoint-to-endpoint snapping (meeting at a crisp corner/chin).
    """
    if not cfg.enable_gap_closing or len(chains) == 0:
        return chains

    def pt_key(pt: np.ndarray) -> tuple[int, int]:
        return (int(round(float(pt[0]) * 2)), int(round(float(pt[1]) * 2)))

    key_counts: dict[tuple[int, int], int] = {}
    for c in chains:
        is_loop = np.linalg.norm(c[0] - c[-1]) < 1.5 and len(c) > 4
        if is_loop:
            continue
        for ep in (c[0], c[-1]):
            k = pt_key(ep)
            key_counts[k] = key_counts.get(k, 0) + 1

    # Build KD-tree of all polyline vertices and track whether each vertex is an open endpoint
    all_pts: list[np.ndarray] = []
    owners: list[int] = []
    pt_indices: list[int] = []
    is_open_ep_flag: list[bool] = []
    for idx, c in enumerate(chains):
        all_pts.append(c)
        owners.extend([idx] * len(c))
        pt_indices.extend(list(range(len(c))))
        flags = [False] * len(c)
        if len(c) >= 2 and not (np.linalg.norm(c[0] - c[-1]) < 1.5 and len(c) > 4):
            flags[0] = key_counts.get(pt_key(c[0]), 0) == 1
            flags[-1] = key_counts.get(pt_key(c[-1]), 0) == 1
        is_open_ep_flag.extend(flags)

    cloud = np.vstack(all_pts)
    owner_arr = np.asarray(owners)
    idx_arr = np.asarray(pt_indices)
    open_ep_arr = np.asarray(is_open_ep_flag)
    tree = cKDTree(cloud)
    cos_cone = math.cos(math.radians(cfg.gap_close_max_angle_deg))
    cos_v_corner = math.cos(math.radians(78.0))  # Wider cone for V-shaped chin/ear corners

    result = [c.copy() for c in chains]
    for ci, c in enumerate(result):
        if len(c) < 3:
            continue
        is_loop = np.linalg.norm(c[0] - c[-1]) < 1.5 and len(c) > 4
        if is_loop:
            continue

        for at_start in (True, False):
            ep = c[0] if at_start else c[-1]
            if key_counts.get(pt_key(ep), 0) != 1:
                continue  # Already connected at a junction

            tangent = _end_tangent(c, at_start=at_start)
            cand_ids = tree.query_ball_point(ep, r=cfg.gap_close_radius_px)
            best_pt: np.ndarray | None = None
            best_cost = float("inf")

            for j in cand_ids:
                own = int(owner_arr[j])
                if own == ci:
                    local_i = int(idx_arr[j])
                    if at_start and local_i < min(10, len(c) - 1):
                        continue
                    if (not at_start) and local_i > max(0, len(c) - 11):
                        continue
                target = cloud[j]
                delta = target - ep
                dist = float(np.linalg.norm(delta))
                if dist < 0.5:
                    continue
                dir_vec = delta / dist
                alignment = float(np.dot(tangent, dir_vec))
                req_cos = cos_v_corner if bool(open_ep_arr[j]) else cos_cone
                if alignment < req_cos and dist > 4.0:
                    continue
                cost = dist * (1.4 - 0.4 * max(alignment, 0.0))
                if bool(open_ep_arr[j]):
                    cost *= 0.85  # Slight preference for closing two facing open ends
                if cost < best_cost:
                    best_cost = cost
                    best_pt = target

            if best_pt is not None:
                if at_start:
                    c = np.vstack([best_pt[None, :], c])
                else:
                    c = np.vstack([c, best_pt[None, :]])
        result[ci] = c

    return result


def _smooth_polyline_preserve_ends(pts: np.ndarray, iterations: int = 2) -> np.ndarray:
    """Apply gentle Laplacian smoothing to interior points while keeping endpoints fixed."""
    if len(pts) <= 3:
        return pts.copy()
    out = pts.copy().astype(np.float32)
    for _ in range(iterations):
        nxt = out.copy()
        nxt[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
        out = nxt
    return out


def _detect_cusps(pts: np.ndarray, cusp_angle_deg: float, step: int = 4) -> list[int]:
    """Detect sharp corner/cusp indices along a polyline so corners stay crisp."""
    n = len(pts)
    if n < 2 * step + 1:
        return [0, n - 1]
    cos_thresh = math.cos(math.radians(cusp_angle_deg))
    corners: list[int] = [0]
    last_c = 0
    for i in range(step, n - step):
        v1 = pts[i] - pts[i - step]
        v2 = pts[i + step] - pts[i]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-4 or n2 < 1e-4:
            continue
        cos_a = float(np.dot(v1, v2) / (n1 * n2))
        if cos_a < cos_thresh and (i - last_c) >= step * 2:
            corners.append(i)
            last_c = i
    if corners[-1] != n - 1:
        corners.append(n - 1)
    return corners


def _fit_single_cubic_bezier(pts: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit one cubic Bezier with exact endpoints via chord-length least squares.

    Args:
        pts: Polyline array ``(M, 2)`` with ``M >= 2``.

    Returns:
        Tuple of ``(4x2 control points array, max Euclidean fitting error in px)``.
    """
    p0 = pts[0]
    p3 = pts[-1]
    m = len(pts)
    if m == 2:
        p1 = p0 + (p3 - p0) / 3.0
        p2 = p0 + 2.0 * (p3 - p0) / 3.0
        return np.stack([p0, p1, p2, p3], axis=0), 0.0

    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
    cum = np.concatenate([[0.0], np.cumsum(diffs)])
    total = float(cum[-1])
    if total < 1e-6:
        return np.stack([p0, p0, p3, p3], axis=0), 0.0
    t = (cum / total).astype(np.float32)

    omt = 1.0 - t
    b0 = (omt**3)[:, None]
    b1 = (3.0 * (omt**2) * t)[:, None]
    b2 = (3.0 * omt * (t**2))[:, None]
    b3 = (t**3)[:, None]

    # Solve min || [b1, b2] [P1; P2] - (pts - b0*P0 - b3*P3) ||^2
    rhs = pts - b0 * p0 - b3 * p3
    A = np.hstack([b1, b2])  # (M, 2)
    # Regularized normal equations prevent ill-conditioning for small M
    ata = A.T @ A + np.eye(2, dtype=np.float32) * 1e-4
    atb = A.T @ rhs  # (2, 2)
    sol = np.linalg.solve(ata, atb)
    p1, p2 = sol[0], sol[1]

    # Guard against wild overshoot control handles
    chord = max(float(np.linalg.norm(p3 - p0)), total * 0.5, 2.0)
    if float(np.linalg.norm(p1 - p0)) > chord * 1.5:
        p1 = p0 + (p1 - p0) * (chord * 1.5 / float(np.linalg.norm(p1 - p0)))
    if float(np.linalg.norm(p2 - p3)) > chord * 1.5:
        p2 = p3 + (p2 - p3) * (chord * 1.5 / float(np.linalg.norm(p2 - p3)))

    fitted = b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3
    max_err = float(np.linalg.norm(fitted - pts, axis=-1).max())
    return np.stack([p0, p1, p2, p3], axis=0), max_err


def _fit_width_profile(radii: np.ndarray, diag: float) -> list[float]:
    """Fit 4 cubic Bernstein width control weights to local EDT radii."""
    if len(radii) == 0:
        return [2.0 / diag] * 4
    r = np.clip(radii.astype(np.float32), 0.65, 25.0)
    if len(r) < 4:
        vals = np.interp(np.linspace(0, len(r) - 1, 4), np.arange(len(r)), r)
        return [round(float(v) / diag, 6) for v in vals]

    t = np.linspace(0.0, 1.0, len(r), dtype=np.float32)
    omt = 1.0 - t
    B = np.stack([omt**3, 3.0 * (omt**2) * t, 3.0 * omt * (t**2), t**3], axis=-1)
    # Solve regularized least squares for smooth pen-pressure profile
    ata = B.T @ B + np.eye(4, dtype=np.float32) * 0.05
    w_ctrl = np.linalg.solve(ata, B.T @ r)
    w_ctrl = np.clip(w_ctrl, 0.55, float(r.max()) * 1.15)
    return [round(float(v) / diag, 6) for v in w_ctrl]


def _fit_recursive_beziers(
    pts: np.ndarray,
    radii: np.ndarray,
    tol_px: float,
    width: int,
    height: int,
    depth: int = 0,
) -> list[dict[str, Any]]:
    """Recursively fit cubic Bezier segments with variable-width profiles."""
    diag = float(max(width, height))
    ctrl, max_err = _fit_single_cubic_bezier(pts)
    if max_err <= tol_px or len(pts) <= 5 or depth >= 5:
        return [
            {
                "p0": [round(float(ctrl[0, 0]) / width, 5), round(float(ctrl[0, 1]) / height, 5)],
                "p1": [round(float(ctrl[1, 0]) / width, 5), round(float(ctrl[1, 1]) / height, 5)],
                "p2": [round(float(ctrl[2, 0]) / width, 5), round(float(ctrl[2, 1]) / height, 5)],
                "p3": [round(float(ctrl[3, 0]) / width, 5), round(float(ctrl[3, 1]) / height, 5)],
                "widths": _fit_width_profile(radii, diag),
            }
        ]

    # Split at point of maximum deviation
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
    cum = np.concatenate([[0.0], np.cumsum(diffs)])
    t = cum / max(float(cum[-1]), 1e-6)
    omt = 1.0 - t
    fitted = (
        (omt**3)[:, None] * ctrl[0]
        + (3.0 * (omt**2) * t)[:, None] * ctrl[1]
        + (3.0 * omt * (t**2))[:, None] * ctrl[2]
        + (t**3)[:, None] * ctrl[3]
    )
    errs = np.linalg.norm(fitted - pts, axis=-1)
    split_idx = int(np.argmax(errs[1:-1]) + 1)
    split_idx = max(2, min(len(pts) - 3, split_idx))

    left = _fit_recursive_beziers(pts[: split_idx + 1], radii[: split_idx + 1], tol_px, width, height, depth + 1)
    right = _fit_recursive_beziers(pts[split_idx:], radii[split_idx:], tol_px, width, height, depth + 1)
    return left + right


def _sample_edt_along_polyline(pts: np.ndarray, edt: np.ndarray) -> np.ndarray:
    """Sample Euclidean distance transform radii along a polyline."""
    h, w = edt.shape
    xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    r = edt[ys, xs].astype(np.float32)
    # Smooth radii lightly to avoid pixel-staircase jitter
    if len(r) >= 5:
        kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float32)
        r = np.convolve(np.pad(r, 2, mode="edge"), kernel, mode="valid")
    return np.clip(r, 0.75, 18.0)


def _reverse_stroke(stroke: dict[str, Any]) -> dict[str, Any]:
    """Reverse the drawing direction of a multi-segment cubic Bezier stroke."""
    rev_segs = []
    for seg in reversed(stroke["segments"]):
        rev_segs.append(
            {
                "p0": list(seg["p3"]),
                "p1": list(seg["p2"]),
                "p2": list(seg["p1"]),
                "p3": list(seg["p0"]),
                "widths": list(reversed(seg["widths"])),
            }
        )
    out = dict(stroke)
    out["segments"] = rev_segs
    return out


def _order_strokes_coarse_to_fine(strokes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order strokes into 3 structural tiers with nearest-neighbor hand-flow chaining."""
    if not strokes:
        return strokes
    lengths = [s["arc_length_px"] for s in strokes]
    p75 = float(np.percentile(lengths, 75)) if len(lengths) >= 4 else 40.0
    p35 = float(np.percentile(lengths, 35)) if len(lengths) >= 4 else 15.0

    buckets: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: []}
    for s in strokes:
        if s["arc_length_px"] >= p75 or (s["is_closed"] and s["arc_length_px"] >= p35):
            s["tier"] = 1  # Structural outer contour
        elif s["arc_length_px"] >= p35:
            s["tier"] = 2  # Primary internal features
        else:
            s["tier"] = 3  # Fine details
        buckets[s["tier"]].append(s)

    ordered: list[dict[str, Any]] = []
    pen_pos = np.array([0.5, 0.2], dtype=np.float32)  # Start near top-center like human drawing

    for tier in (1, 2, 3):
        pool = sorted(buckets[tier], key=lambda s: -s["arc_length_px"])
        while pool:
            if not ordered:
                nxt = pool.pop(0)
            else:
                # Choose stroke balancing spatial proximity and longer structural priority
                best_idx = 0
                best_cost = float("inf")
                best_rev = False
                for i, cand in enumerate(pool):
                    p_s = np.array(cand["segments"][0]["p0"], dtype=np.float32)
                    p_e = np.array(cand["segments"][-1]["p3"], dtype=np.float32)
                    d_s = float(np.linalg.norm(p_s - pen_pos))
                    d_e = float(np.linalg.norm(p_e - pen_pos))
                    dist = min(d_s, d_e)
                    # Slight length bonus so major contours still lead within tier
                    cost = dist - 0.00018 * cand["arc_length_px"]
                    if cost < best_cost:
                        best_cost = cost
                        best_idx = i
                        best_rev = d_e < d_s
                nxt = pool.pop(best_idx)
                if best_rev and not nxt.get("is_closed"):
                    nxt = _reverse_stroke(nxt)
            ordered.append(nxt)
            pen_pos = np.array(nxt["segments"][-1]["p3"], dtype=np.float32)

    for idx, s in enumerate(ordered):
        s["id"] = f"s_{idx:03d}"
    return ordered


def build_construction_guides(
    ink_mask: np.ndarray,
    strokes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Derive geometric construction guides (proportion box, axes, mass ellipses, gesture chords).

    Args:
        ink_mask: Binary ``(H, W)`` ink mask (1 = ink).
        strokes: Ordered vector strokes.

    Returns:
        List of geometric guide primitives in normalized ``[0, 1]`` coordinates.
    """
    h, w = ink_mask.shape
    ys, xs = np.where(ink_mask > 0)
    if len(xs) < 20:
        return []

    guides: list[dict[str, Any]] = []
    min_x, max_x = float(xs.min()) / w, float(xs.max()) / w
    min_y, max_y = float(ys.min()) / h, float(ys.max()) / h
    cx = float(xs.mean()) / w
    cy = float(ys.mean()) / h

    # 1. Proportion bounding frame (4 light structural lines)
    guides.append({"kind": "rect", "x": round(min_x, 4), "y": round(min_y, 4),
                   "w": round(max_x - min_x, 4), "h": round(max_y - min_y, 4), "label": "構圖比例框"})

    # 2. Primary symmetry / balance axis (PCA-tilted vertical axis through centroid)
    pts_norm = np.stack([xs / float(w), ys / float(h)], axis=-1).astype(np.float32)
    centered = pts_norm - np.array([cx, cy], dtype=np.float32)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, int(np.argmax(eigvals))]
    # Ensure vertical-ish orientation for central balance line; otherwise keep vertical
    if abs(major[1]) < 0.5:
        axis_v = np.array([0.0, 1.0], dtype=np.float32)
    else:
        axis_v = major / max(float(np.linalg.norm(major)), 1e-6)
        if axis_v[1] < 0:
            axis_v = -axis_v
    axis_h = np.array([-axis_v[1], axis_v[0]], dtype=np.float32)

    half_h = 0.52 * (max_y - min_y)
    half_w = 0.52 * (max_x - min_x)
    v0 = np.clip(np.array([cx, cy]) - axis_v * half_h, 0.02, 0.98)
    v1 = np.clip(np.array([cx, cy]) + axis_v * half_h, 0.02, 0.98)
    h0 = np.clip(np.array([cx, cy]) - axis_h * half_w, 0.02, 0.98)
    h1 = np.clip(np.array([cx, cy]) + axis_h * half_w, 0.02, 0.98)
    guides.append({"kind": "line", "x1": round(float(v0[0]), 4), "y1": round(float(v0[1]), 4),
                   "x2": round(float(v1[0]), 4), "y2": round(float(v1[1]), 4), "label": "中軸對稱線"})
    guides.append({"kind": "line", "x1": round(float(h0[0]), 4), "y1": round(float(h0[1]), 4),
                   "x2": round(float(h1[0]), 4), "y2": round(float(h1[1]), 4), "label": "水平比例線"})

    # 3. Primary mass ellipse (like Loomis head/body mass blocking)
    # Dilate ink slightly to capture main outer silhouette mass
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    closed_mass = cv2.morphologyEx((ink_mask * 255).astype(np.uint8), cv2.MORPH_CLOSE, k_close)
    contours, _ = cv2.findContours(closed_mass, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for cnt in contours[:2]:
        if len(cnt) >= 12 and cv2.contourArea(cnt) > (w * h * 0.015):
            (ecx, ecy), (ew, eh), angle = cv2.fitEllipse(cnt)
            rx = min(0.48, max(0.04, (ew * 0.44) / w))
            ry = min(0.48, max(0.04, (eh * 0.44) / h))
            guides.append(
                {
                    "kind": "ellipse",
                    "cx": round(float(ecx) / w, 4),
                    "cy": round(float(ecy) / h, 4),
                    "rx": round(float(rx), 4),
                    "ry": round(float(ry), 4),
                    "angle": round(float(angle), 2),
                    "label": "主體量體輔助圓",
                }
            )

    # 4. Dominant gesture chords from top Tier-1 structural strokes
    t1_strokes = [s for s in strokes if s["tier"] == 1][:8]
    for s in t1_strokes:
        p0 = s["segments"][0]["p0"]
        p3 = s["segments"][-1]["p3"]
        chord = math.hypot(p3[0] - p0[0], p3[1] - p0[1])
        if chord >= 0.08:
            guides.append(
                {
                    "kind": "line",
                    "x1": round(float(p0[0]), 4),
                    "y1": round(float(p0[1]), 4),
                    "x2": round(float(p3[0]), 4),
                    "y2": round(float(p3[1]), 4),
                    "label": "主結構動態弦線",
                }
            )

    return guides


def build_rough_draft_strokes(
    strokes: list[dict[str, Any]],
    width: int,
    height: int,
    max_rough: int = 90,
) -> list[dict[str, Any]]:
    """Build simplified loose pencil-draft strokes from Tier-1 & Tier-2 structural curves.

    Each multi-segment ink stroke is simplified into a single coarse cubic Bezier
    arc with slight tangent overshoot (mimicking loose underdrawing pencil sweeps).
    """
    candidates = [s for s in strokes if s["tier"] in (1, 2) and s["arc_length_px"] >= 20.0]
    candidates = candidates[:max_rough]
    scale = np.array([width, height], dtype=np.float32)
    rough_list: list[dict[str, Any]] = []

    for idx, s in enumerate(candidates):
        pts_list = []
        for seg_i, seg in enumerate(s["segments"]):
            pts = sample_cubic_bezier(
                np.array(seg["p0"], dtype=np.float32) * scale,
                np.array(seg["p1"], dtype=np.float32) * scale,
                np.array(seg["p2"], dtype=np.float32) * scale,
                np.array(seg["p3"], dtype=np.float32) * scale,
                num_samples=8,
            )
            pts_list.append(pts[1:] if seg_i > 0 else pts)
        poly = np.vstack(pts_list)
        if len(poly) < 3:
            continue

        # Fit 1 coarse cubic (or 2 for closed/long arcs) to capture loose sketch gesture
        ctrl, err = _fit_single_cubic_bezier(poly)
        segs_out: list[dict[str, Any]] = []
        if err > 14.0 and len(poly) >= 10:
            mid = len(poly) // 2
            c1, _ = _fit_single_cubic_bezier(poly[: mid + 1])
            c2, _ = _fit_single_cubic_bezier(poly[mid:])
            raw_ctrls = [c1, c2]
        else:
            raw_ctrls = [ctrl]

        # Add subtle 3.5px pencil overshoot at open start/end for hand-sketched feel
        if not s.get("is_closed"):
            first_c = raw_ctrls[0].copy()
            v_start = first_c[0] - first_c[1]
            n_s = float(np.linalg.norm(v_start))
            if n_s > 1e-4:
                first_c[0] = np.clip(first_c[0] + (v_start / n_s) * 3.5, 0, width - 1)
            raw_ctrls[0] = first_c

            last_c = raw_ctrls[-1].copy()
            v_end = last_c[3] - last_c[2]
            n_e = float(np.linalg.norm(v_end))
            if n_e > 1e-4:
                last_c[3] = np.clip(last_c[3] + (v_end / n_e) * 3.5, 0, width - 1)
            raw_ctrls[-1] = last_c

        for c in raw_ctrls:
            segs_out.append(
                {
                    "p0": [round(float(c[0, 0]) / width, 5), round(float(c[0, 1]) / height, 5)],
                    "p1": [round(float(c[1, 0]) / width, 5), round(float(c[1, 1]) / height, 5)],
                    "p2": [round(float(c[2, 0]) / width, 5), round(float(c[2, 1]) / height, 5)],
                    "p3": [round(float(c[3, 0]) / width, 5), round(float(c[3, 1]) / height, 5)],
                }
            )

        rough_item = {
            "id": f"rough_{idx:03d}",
            "source_stroke_id": s["id"],
            "tier": s["tier"],
            "segments": segs_out,
        }
        rough_item["d"] = build_centerline_path(rough_item, width, height)
        rough_list.append(rough_item)

    return rough_list


def build_tapered_envelope_path(
    stroke: dict[str, Any], width: int, height: int, samples_per_seg: int = 16
) -> str:
    """Convert a variable-width Bezier stroke into a closed filled SVG envelope path."""
    scale = np.array([width, height], dtype=np.float32)
    diag = float(max(width, height))
    center_pts: list[np.ndarray] = []
    radii_list: list[np.ndarray] = []

    for seg_i, seg in enumerate(stroke["segments"]):
        pts = sample_cubic_bezier(
            np.array(seg["p0"], dtype=np.float32) * scale,
            np.array(seg["p1"], dtype=np.float32) * scale,
            np.array(seg["p2"], dtype=np.float32) * scale,
            np.array(seg["p3"], dtype=np.float32) * scale,
            num_samples=samples_per_seg,
        )
        r = sample_cubic_width(seg["widths"], num_samples=samples_per_seg) * diag
        if seg_i > 0:
            pts = pts[1:]
            r = r[1:]
        center_pts.append(pts)
        radii_list.append(r)

    if not center_pts:
        return ""

    spine = np.vstack(center_pts)
    radii = np.concatenate(radii_list)
    if len(spine) < 2:
        return ""

    # Compute smooth normals along spine
    tangents = np.zeros_like(spine)
    tangents[0] = spine[1] - spine[0]
    tangents[-1] = spine[-1] - spine[-2]
    if len(spine) > 2:
        tangents[1:-1] = spine[2:] - spine[:-2]
    norms = np.linalg.norm(tangents, axis=-1, keepdims=True)
    tangents = tangents / np.maximum(norms, 1e-6)
    normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=-1)

    left = spine + normals * radii[:, None]
    right = spine - normals * radii[:, None]

    outline = np.vstack([left, right[::-1]])
    cmds = [f"M {outline[0, 0]:.2f},{outline[0, 1]:.2f}"]
    for pt in outline[1:]:
        cmds.append(f"L {pt[0]:.2f},{pt[1]:.2f}")
    cmds.append("Z")
    return " ".join(cmds)


def build_centerline_path(stroke: dict[str, Any], width: int, height: int) -> str:
    """Build standard SVG cubic Bezier centerline path string."""
    segs = stroke["segments"]
    if not segs:
        return ""
    p0 = segs[0]["p0"]
    parts = [f"M {p0[0] * width:.2f},{p0[1] * height:.2f}"]
    for seg in segs:
        p1, p2, p3 = seg["p1"], seg["p2"], seg["p3"]
        parts.append(
            f"C {p1[0] * width:.2f},{p1[1] * height:.2f} "
            f"{p2[0] * width:.2f},{p2[1] * height:.2f} "
            f"{p3[0] * width:.2f},{p3[1] * height:.2f}"
        )
    if stroke.get("is_closed"):
        parts.append("Z")
    return " ".join(parts)


def extract_flatting_regions(
    strokes: list[dict[str, Any]],
    solid_fills: list[list[list[float]]],
    width: int,
    height: int,
    max_regions: int = 80,
) -> list[dict[str, Any]]:
    """Extract enclosed planar regions bounded by the vector strokes for paint-bucket flatting.

    Args:
        strokes: Final vector strokes.
        solid_fills: Solid fill polygons.
        width: Canvas width.
        height: Canvas height.
        max_regions: Maximum number of interior regions to return.

    Returns:
        List of flatting region dicts containing simplified SVG path and area.
    """
    barrier = np.zeros((height, width), dtype=np.uint8)
    scale = np.array([width, height], dtype=np.float32)

    for poly in solid_fills:
        pts = (np.asarray(poly, dtype=np.float32) * scale).round().astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(barrier, [pts], 255)

    for stroke in strokes:
        for seg in stroke["segments"]:
            pts = sample_cubic_bezier(
                np.array(seg["p0"], dtype=np.float32) * scale,
                np.array(seg["p1"], dtype=np.float32) * scale,
                np.array(seg["p2"], dtype=np.float32) * scale,
                np.array(seg["p3"], dtype=np.float32) * scale,
                num_samples=16,
            ).round().astype(np.int32)
            cv2.polylines(barrier, [pts], isClosed=False, color=255, thickness=2)

    interior = (barrier == 0).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(interior, connectivity=4)

    # Identify exterior background labels touching image borders
    border_labels = set(labels[0, :].tolist()) | set(labels[-1, :].tolist()) | set(labels[:, 0].tolist()) | set(labels[:, -1].tolist())

    # Soft pastel palette for preview
    palette = [
        "#fde2e4", "#e2ece9", "#cddafd", "#fff1e6", "#eae4e9",
        "#dfe7fd", "#f0efeb", "#d8f3dc", "#ffcfd2", "#f1c0e8",
        "#cfbaf0", "#a3c4f3", "#90dbf4", "#98f5e1", "#fbf8cc",
    ]

    regions: list[dict[str, Any]] = []
    for lbl in range(1, num_labels):
        if lbl in border_labels:
            continue
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 45:
            continue
        region_mask = (labels == lbl).astype(np.uint8) * 255
        contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        approx = cv2.approxPolyDP(cnt, epsilon=1.6, closed=True)
        if len(approx) < 3:
            continue
        d_parts = [f"M {approx[0][0][0]:.1f},{approx[0][0][1]:.1f}"]
        for p in approx[1:]:
            d_parts.append(f"L {p[0][0]:.1f},{p[0][1]:.1f}")
        d_parts.append("Z")
        regions.append(
            {
                "id": f"reg_{len(regions):03d}",
                "d": " ".join(d_parts),
                "area": area,
                "centroid": [round(float(centroids[lbl][0]), 1), round(float(centroids[lbl][1]), 1)],
                "default_color": palette[len(regions) % len(palette)],
            }
        )

    regions.sort(key=lambda r: -r["area"])
    return regions[:max_regions]


def export_dual_svg(
    strokes: list[dict[str, Any]],
    solid_fills: list[list[list[float]]],
    width: int,
    height: int,
    mode: str = "envelope",
    construction_guides: list[dict[str, Any]] | None = None,
    rough_strokes: list[dict[str, Any]] | None = None,
) -> str:
    """Export strokes as Envelope SVG, Editable Centerline SVG, or 4-Layer Process SVG.

    Args:
        strokes: Vector stroke list.
        solid_fills: Solid fill polygons.
        width: SVG viewBox width.
        height: SVG viewBox height.
        mode: ``'envelope'``, ``'centerline'``, or ``'layered'`` (includes
            construction guides, rough draft, tapered ink, and solid fills).
        construction_guides: Optional Stage-1 geometric guide primitives.
        rough_strokes: Optional Stage-2 simplified pencil-draft strokes.

    Returns:
        Complete SVG XML string.
    """
    diag = float(max(width, height))
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '  <rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    if mode == "layered" and construction_guides:
        lines.append('  <g id="stage-1-construction-guides" fill="none" stroke="#3b82f6" stroke-opacity="0.32" stroke-width="1.1" stroke-dasharray="5 4">')
        for idx, g in enumerate(construction_guides):
            if g["kind"] == "rect":
                lines.append(
                    f'    <rect id="guide_{idx:02d}" x="{g["x"]*width:.2f}" y="{g["y"]*height:.2f}" width="{g["w"]*width:.2f}" height="{g["h"]*height:.2f}"/>'
                )
            elif g["kind"] == "line":
                lines.append(
                    f'    <line id="guide_{idx:02d}" x1="{g["x1"]*width:.2f}" y1="{g["y1"]*height:.2f}" x2="{g["x2"]*width:.2f}" y2="{g["y2"]*height:.2f}"/>'
                )
            elif g["kind"] == "ellipse":
                cx, cy = g["cx"] * width, g["cy"] * height
                rx, ry = g["rx"] * width, g["ry"] * height
                lines.append(
                    f'    <ellipse id="guide_{idx:02d}" cx="{cx:.2f}" cy="{cy:.2f}" rx="{rx:.2f}" ry="{ry:.2f}" transform="rotate({g["angle"]:.2f} {cx:.2f} {cy:.2f})"/>'
                )
        lines.append("  </g>")

    if mode == "layered" and rough_strokes:
        lines.append('  <g id="stage-2-rough-draft" fill="none" stroke="#64748b" stroke-opacity="0.38" stroke-width="1.35" stroke-linecap="round">')
        for r in rough_strokes:
            d = r.get("d") or build_centerline_path(r, width, height)
            lines.append(f'    <path id="{r["id"]}" d="{d}"/>')
        lines.append("  </g>")

    if solid_fills:
        lines.append('  <g id="solid-fills" fill="#111111" stroke="none">')
        for idx, poly in enumerate(solid_fills):
            pts_str = " ".join(f"{p[0] * width:.2f},{p[1] * height:.2f}" for p in poly)
            lines.append(f'    <polygon id="fill_{idx:03d}" points="{pts_str}"/>')
        lines.append("  </g>")

    if mode == "centerline":
        lines.append('  <g id="editable-centerlines" fill="none" stroke="#111111" stroke-linecap="round" stroke-linejoin="round">')
        for s in strokes:
            d = build_centerline_path(s, width, height)
            mean_w = float(np.mean([w for seg in s["segments"] for w in seg["widths"]])) * diag * 2.0
            meta = json.dumps([seg["widths"] for seg in s["segments"]])
            lines.append(
                f'    <path id="{s["id"]}" d="{d}" stroke-width="{max(0.8, mean_w):.2f}" data-tier="{s["tier"]}" data-widths=\'{meta}\'/>'
            )
        lines.append("  </g>")
    else:
        lines.append('  <g id="variable-width-strokes" fill="#111111" stroke="none">')
        for s in strokes:
            d = build_tapered_envelope_path(s, width, height)
            if d:
                lines.append(f'    <path id="{s["id"]}" d="{d}" data-tier="{s["tier"]}"/>')
        lines.append("  </g>")

    lines.append("</svg>")
    return "\n".join(lines)


def vectorize_lineart(
    image_rgb: np.ndarray,
    config: PipelineConfig | None = None,
    precomputed_ink_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run the full Topology-First variable-width cubic Bezier vectorization pipeline.

    Args:
        image_rgb: Input RGB or grayscale uint8 image.
        config: Optional pipeline configuration.
        precomputed_ink_mask: Optional binary ``(H, W)`` ink mask (1 = ink).

    Returns:
        Dictionary containing structured strokes, solid fills, flatting regions,
        both SVG strings, and quantitative topology/fidelity metrics.
    """
    cfg = config or PipelineConfig()
    t0 = time.perf_counter()

    ink_mask = (
        precomputed_ink_mask.astype(np.uint8)
        if precomputed_ink_mask is not None
        else clean_lineart_to_ink_mask(image_rgb)
    )
    h, w = ink_mask.shape

    if cfg.enable_solid_separation:
        stroke_mask, edt, solid_fills = separate_solid_fills(ink_mask, cfg.max_stroke_radius_px)
    else:
        stroke_mask = ink_mask.copy()
        edt = distance_transform_edt(ink_mask > 0).astype(np.float32)
        solid_fills = []

    skel = skeletonize(stroke_mask > 0).astype(np.uint8)
    raw_chains, _ = _extract_raw_chains(skel)
    cleaned_chains = _prune_spurs_and_merge_junctions(raw_chains, cfg)
    closed_chains = _close_endpoint_gaps(cleaned_chains, cfg)

    strokes: list[dict[str, Any]] = []
    for idx, chain in enumerate(closed_chains):
        arc_len = _polyline_length(chain)
        if arc_len < cfg.min_stroke_length_px:
            continue
        is_closed = bool(np.linalg.norm(chain[0] - chain[-1]) < 2.5 and len(chain) >= 6)
        smoothed = _smooth_polyline_preserve_ends(chain, iterations=2)
        radii = _sample_edt_along_polyline(smoothed, edt)

        # Taper free tips slightly for hand-drawn pen pressure feel
        if not is_closed and len(radii) >= 4:
            radii[0] = min(radii[0], max(0.7, radii[1] * 0.65))
            radii[-1] = min(radii[-1], max(0.7, radii[-2] * 0.65))

        cusps = _detect_cusps(smoothed, cfg.cusp_angle_deg)
        segments: list[dict[str, Any]] = []
        for k in range(len(cusps) - 1):
            a, b = cusps[k], cusps[k + 1]
            if b - a < 1:
                continue
            sub_pts = smoothed[a : b + 1]
            sub_r = radii[a : b + 1]
            segments.extend(_fit_recursive_beziers(sub_pts, sub_r, cfg.fit_tolerance_px, w, h))

        if not segments:
            continue

        strokes.append(
            {
                "id": f"s_{idx:03d}",
                "segments": segments,
                "arc_length_px": round(arc_len, 2),
                "is_closed": is_closed,
                "tier": 2,
            }
        )

    if cfg.enable_coarse_to_fine_order:
        strokes = _order_strokes_coarse_to_fine(strokes)

    # Precompute SVG paths and 4-stage vector drawing process layers
    for s in strokes:
        s["centerline_d"] = build_centerline_path(s, w, h)
        s["envelope_d"] = build_tapered_envelope_path(s, w, h)

    construction_guides = build_construction_guides(ink_mask, strokes)
    rough_strokes = build_rough_draft_strokes(strokes, w, h)
    flatting_regions = extract_flatting_regions(strokes, solid_fills, w, h)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    metrics = evaluate_vectorization(strokes, solid_fills, ink_mask.astype(np.float32), elapsed_ms)
    svg_envelope = export_dual_svg(strokes, solid_fills, w, h, mode="envelope")
    svg_centerline = export_dual_svg(strokes, solid_fills, w, h, mode="centerline")
    svg_layered = export_dual_svg(
        strokes,
        solid_fills,
        w,
        h,
        mode="layered",
        construction_guides=construction_guides,
        rough_strokes=rough_strokes,
    )

    return {
        "width": w,
        "height": h,
        "strokes": strokes,
        "construction_guides": construction_guides,
        "rough_strokes": rough_strokes,
        "solid_fills": solid_fills,
        "flatting_regions": flatting_regions,
        "svg_envelope": svg_envelope,
        "svg_centerline": svg_centerline,
        "svg_layered": svg_layered,
        "metrics": metrics,
        "ink_mask": ink_mask,
    }
