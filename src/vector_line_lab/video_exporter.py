"""4-Stage Vector Drawing Process HD Video Exporter (MP4 H.264 & WebM VP9).

Renders progressive cubic Bezier strokes with glowing pen-nib tracking,
blue dashed construction guides, gray simplified pencil rough drafts,
smooth draft fade-out, and solid ink fills using incremental OpenCV drawing
piped directly to FFmpeg.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .metrics import sample_cubic_bezier, sample_cubic_width

STAGE_S1_END = 0.14
STAGE_S2_END = 0.34
STAGE_S3_END = 0.90  # Leave final 10% for solid fills + finished artwork hold


def _draw_dashed_line(
    img: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_len: int = 8,
    gap_len: int = 6,
) -> None:
    """Draw an anti-aliased dashed line segment on an OpenCV BGR image."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    ux, uy = dx / dist, dy / dist
    step = dash_len + gap_len
    pos = 0.0
    while pos < dist:
        end_pos = min(dist, pos + dash_len)
        a = (int(round(p1[0] + ux * pos)), int(round(p1[1] + uy * pos)))
        b = (int(round(p1[0] + ux * end_pos)), int(round(p1[1] + uy * end_pos)))
        cv2.line(img, a, b, color, thickness=thickness, lineType=cv2.LINE_AA)
        pos += step


def _draw_guide(img: np.ndarray, g: dict[str, Any], size: int, color: tuple[int, int, int]) -> tuple[int, int] | None:
    """Draw one Stage-1 geometric guide primitive and return a pen tip coordinate."""
    kind = g.get("kind")
    if kind == "rect":
        x0, y0 = int(round(g["x"] * size)), int(round(g["y"] * size))
        x1, y1 = int(round((g["x"] + g["w"]) * size)), int(round((g["y"] + g["h"]) * size))
        _draw_dashed_line(img, (x0, y0), (x1, y0), color, 1)
        _draw_dashed_line(img, (x1, y0), (x1, y1), color, 1)
        _draw_dashed_line(img, (x1, y1), (x0, y1), color, 1)
        _draw_dashed_line(img, (x0, y1), (x0, y0), color, 1)
        return (x1, y1)
    if kind == "line":
        p1 = (int(round(g["x1"] * size)), int(round(g["y1"] * size)))
        p2 = (int(round(g["x2"] * size)), int(round(g["y2"] * size)))
        _draw_dashed_line(img, p1, p2, color, 1)
        return p2
    if kind == "ellipse":
        cx, cy = int(round(g["cx"] * size)), int(round(g["cy"] * size))
        rx, ry = max(2, int(round(g["rx"] * size))), max(2, int(round(g["ry"] * size)))
        angle = float(g.get("angle", 0.0))
        cv2.ellipse(img, (cx, cy), (rx, ry), angle, 0, 360, color, thickness=1, lineType=cv2.LINE_AA)
        return (min(size - 1, cx + rx), cy)
    return None


def _precompute_stroke_polylines(
    strokes: list[dict[str, Any]],
    size: int,
    with_radii: bool = True,
) -> list[tuple[np.ndarray, np.ndarray | None]]:
    """Sample all stroke spines (and optional variable widths) once in pixel space."""
    out: list[tuple[np.ndarray, np.ndarray | None]] = []
    scale = np.array([size, size], dtype=np.float32)
    for s in strokes:
        pts_list: list[np.ndarray] = []
        r_list: list[np.ndarray] = []
        for idx, seg in enumerate(s["segments"]):
            pts = sample_cubic_bezier(
                np.array(seg["p0"], dtype=np.float32) * scale,
                np.array(seg["p1"], dtype=np.float32) * scale,
                np.array(seg["p2"], dtype=np.float32) * scale,
                np.array(seg["p3"], dtype=np.float32) * scale,
                num_samples=16,
            )
            pts_list.append(pts[1:] if idx > 0 else pts)
            if with_radii and "widths" in seg:
                r = sample_cubic_width(seg["widths"], num_samples=16) * float(size)
                r_list.append(r[1:] if idx > 0 else r)
        if not pts_list:
            continue
        spine = np.vstack(pts_list)
        radii = np.concatenate(r_list) if (with_radii and r_list) else None
        out.append((spine, radii))
    return out


def _draw_tapered_partial(
    img: np.ndarray,
    spine: np.ndarray,
    radii: np.ndarray | None,
    fraction: float,
    color: tuple[int, int, int] = (17, 17, 17),
) -> tuple[int, int]:
    """Draw a variable-width stroke progressively up to ``fraction`` in ``(0, 1]``."""
    n = len(spine)
    limit = n if fraction >= 0.999 else max(2, min(n, int(math.ceil(n * fraction))))
    for i in range(limit - 1):
        a = (int(round(float(spine[i, 0]))), int(round(float(spine[i, 1]))))
        b = (int(round(float(spine[i + 1, 0]))), int(round(float(spine[i + 1, 1]))))
        if radii is not None:
            thick = max(1, int(round(float(radii[i] + radii[i + 1]))))
        else:
            thick = 2
        cv2.line(img, a, b, color, thickness=thick, lineType=cv2.LINE_AA)
    tip = spine[limit - 1]
    return (int(round(float(tip[0]))), int(round(float(tip[1]))))


def _draw_hud(
    frame: np.ndarray,
    stage_text: str,
    progress: float,
    pen_tip: tuple[int, int] | None,
    pen_bgr: tuple[int, int, int],
) -> None:
    """Draw subtle pen nib cursor and bottom progress bar onto a video frame."""
    h, w, _ = frame.shape
    if pen_tip is not None:
        overlay = frame.copy()
        cv2.circle(overlay, pen_tip, 11, pen_bgr, -1, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0.0, frame)
        cv2.circle(frame, pen_tip, 5, pen_bgr, -1, lineType=cv2.LINE_AA)
        cv2.circle(frame, pen_tip, 5, (255, 255, 255), 1, lineType=cv2.LINE_AA)

    # Subtle bottom bar + ASCII stage label (OpenCV Hershey font is ASCII-only)
    bar_h = 28
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (20, 25, 37), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0.0, frame)
    cv2.rectangle(frame, (0, h - 3), (int(w * min(1.0, progress)), h), (182, 217, 61), -1)
    cv2.putText(
        frame,
        stage_text,
        (12, h - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (232, 238, 252),
        1,
        cv2.LINE_AA,
    )


def render_process_video_bytes(
    strokes: list[dict[str, Any]],
    construction_guides: list[dict[str, Any]],
    rough_strokes: list[dict[str, Any]],
    solid_fills: list[list[list[float]]],
    video_format: str = "mp4",
    size: int = 768,
    fps: int = 30,
    duration_sec: float = 8.0,
    keep_draft: bool = False,
) -> tuple[bytes, str]:
    """Render the complete 4-stage vector drawing process into MP4 (H.264) or WebM (VP9).

    Args:
        strokes: Ordered variable-width cubic Bezier strokes.
        construction_guides: Stage-1 geometric guide primitives.
        rough_strokes: Stage-2 simplified pencil-draft strokes.
        solid_fills: Stage-4 solid fill polygons.
        video_format: ``'mp4'`` (H.264) or ``'webm'`` (VP9).
        size: Square output resolution (must be even).
        fps: Frames per second.
        duration_sec: Target video duration in seconds.
        keep_draft: Keep guides and rough draft visible through final frame.

    Returns:
        Tuple of ``(video_bytes, mime_type)``.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg is not available on PATH for server-side video encoding.")

    size = (int(size) // 2) * 2
    total_frames = max(30, int(round(duration_sec * fps)))
    ink_sampled = _precompute_stroke_polylines(strokes, size, with_radii=True)
    rough_sampled = _precompute_stroke_polylines(rough_strokes, size, with_radii=False)

    # Persistent white backing canvas for completed Stage-3 ink strokes (incremental O(1)/frame!)
    ink_accum = np.full((size, size, 3), 255, dtype=np.uint8)
    ink_drawn_count = 0

    # Pre-render solid fills layer for fast alpha blending in Stage 4
    solid_layer = np.full((size, size, 3), 255, dtype=np.uint8)
    scale = np.array([size, size], dtype=np.float32)
    for poly in solid_fills:
        pts = (np.asarray(poly, dtype=np.float32) * scale).round().astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(solid_layer, [pts], (17, 17, 17), lineType=cv2.LINE_AA)

    suffix = ".webm" if video_format == "webm" else ".mp4"
    mime = "video/webm" if video_format == "webm" else "video/mp4"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{size}x{size}",
            "-r", str(fps),
            "-i", "-",
        ]
        if video_format == "webm":
            cmd += [
                "-c:v", "libvpx-vp9",
                "-crf", "30",
                "-b:v", "0",
                "-deadline", "realtime",
                "-cpu-used", "6",
                "-pix_fmt", "yuv420p",
                str(tmp_path),
            ]
        else:
            cmd += [
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "19",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(tmp_path),
            ]

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None

        for f_idx in range(total_frames):
            # Hold final artwork cleanly on the last ~0.6s
            p = min(1.0, f_idx / max(total_frames - int(fps * 0.6), 1))

            draft_fade = 1.0
            if (not keep_draft) and p > 0.60:
                draft_fade = max(0.0, 1.0 - (p - 0.60) / (0.94 - 0.60))

            # Advance persistent ink accumulator for completed Stage-3 strokes
            if p >= STAGE_S2_END and ink_sampled:
                s3_frac = min(1.0, (p - STAGE_S2_END) / (STAGE_S3_END - STAGE_S2_END))
                target_full = int(math.floor(s3_frac * len(ink_sampled)))
                while ink_drawn_count < min(target_full, len(ink_sampled)):
                    sp, rd = ink_sampled[ink_drawn_count]
                    _draw_tapered_partial(ink_accum, sp, rd, 1.0)
                    ink_drawn_count += 1

            frame = ink_accum.copy()
            pen_tip: tuple[int, int] | None = None
            pen_bgr = (70, 70, 239)  # Red BGR
            stage_label = "VectorLineLab"

            # Composite fading Stage-1 guides + Stage-2 rough draft beneath/over white areas
            if draft_fade > 0.02:
                draft_layer = np.full((size, size, 3), 255, dtype=np.uint8)
                # Stage 1: Blue construction guides
                if construction_guides:
                    s1_frac = min(1.0, p / STAGE_S1_END)
                    vis_g = max(1, int(math.ceil(len(construction_guides) * s1_frac)))
                    for gi in range(min(vis_g, len(construction_guides))):
                        gtip = _draw_guide(draft_layer, construction_guides[gi], size, (246, 130, 59))
                        if p < STAGE_S1_END and gi == vis_g - 1:
                            pen_tip = gtip
                            pen_bgr = (235, 99, 37)
                            stage_label = f"Stage 1/4: Construction Guides ({vis_g}/{len(construction_guides)})"

                # Stage 2: Gray simplified pencil rough draft
                if p >= STAGE_S1_END and rough_sampled:
                    s2_frac = min(1.0, (p - STAGE_S1_END) / (STAGE_S2_END - STAGE_S1_END))
                    exact_r = s2_frac * len(rough_sampled)
                    full_r = int(math.floor(exact_r))
                    part_r = exact_r - full_r
                    for ri in range(min(full_r, len(rough_sampled))):
                        _draw_tapered_partial(draft_layer, rough_sampled[ri][0], None, 1.0, color=(155, 145, 135))
                    if p < STAGE_S2_END and full_r < len(rough_sampled) and part_r > 0.02:
                        pen_tip = _draw_tapered_partial(
                            draft_layer, rough_sampled[full_r][0], None, part_r, color=(120, 110, 100)
                        )
                        pen_bgr = (139, 116, 100)
                        stage_label = f"Stage 2/4: Rough Pencil Draft ({full_r + 1}/{len(rough_sampled)})"

                # Blend draft_layer smoothly with white according to draft_fade, then multiply onto frame
                alpha_d = 0.55 * draft_fade
                faded_draft = cv2.addWeighted(
                    draft_layer, alpha_d, np.full_like(draft_layer, 255), 1.0 - alpha_d, 0.0
                )
                frame = np.minimum(frame, faded_draft)

            # Active partial Stage-3 stroke
            if STAGE_S2_END <= p < STAGE_S3_END and ink_sampled:
                s3_frac = (p - STAGE_S2_END) / (STAGE_S3_END - STAGE_S2_END)
                exact_i = s3_frac * len(ink_sampled)
                full_i = int(math.floor(exact_i))
                part_i = exact_i - full_i
                if full_i < len(ink_sampled) and part_i > 0.01:
                    sp, rd = ink_sampled[full_i]
                    pen_tip = _draw_tapered_partial(frame, sp, rd, part_i)
                pen_bgr = (70, 70, 239)
                cur_n = min(len(ink_sampled), full_i + 1)
                stage_label = f"Stage 3/4: Variable-Width Bezier Ink ({cur_n}/{len(ink_sampled)})"

            # Stage 4: Solid fills fade-in + finished hold
            if p >= STAGE_S3_END:
                s4_frac = min(1.0, (p - STAGE_S3_END) / (1.0 - STAGE_S3_END))
                if solid_fills:
                    faded_solid = cv2.addWeighted(
                        solid_layer, s4_frac, np.full_like(solid_layer, 255), 1.0 - s4_frac, 0.0
                    )
                    frame = np.minimum(frame, faded_solid)
                pen_tip = None
                stage_label = f"Stage 4/4: Finished Vector Lineart ({len(ink_sampled)} strokes)"

            _draw_hud(frame, stage_label, p, pen_tip, pen_bgr)
            proc.stdin.write(frame.tobytes())

        proc.stdin.close()
        stderr_data = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with code {ret}: {stderr_data.decode('utf-8', errors='ignore')[-400:]}")

        return tmp_path.read_bytes(), mime
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
