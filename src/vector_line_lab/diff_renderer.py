"""Differentiable variable-width cubic Bezier renderers and H1 validation.

Compares the original Turn-4 fixed-smoothness MSE renderer against an improved
multi-scale Gaussian-pyramid + smoothness-annealed + AABB-cropped Capsule SDF
renderer, and provides a topology-locked differentiable refinement pass.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class OriginalTurn4BezierRenderer(nn.Module):
    """Faithful reproduction of the Turn-4 pure PyTorch Capsule SDF renderer."""

    def __init__(
        self,
        height: int = 256,
        width: int = 256,
        num_samples: int = 48,
        chunk_size: int = 16,
    ) -> None:
        """Initialize grid and Bernstein basis buffers.

        Args:
            height: Output canvas height in pixels.
            width: Output canvas width in pixels.
            num_samples: Number of sample points along each cubic Bezier curve.
            chunk_size: Number of strokes evaluated per broadcast chunk.
        """
        super().__init__()
        self.height = height
        self.width = width
        self.num_samples = num_samples
        self.chunk_size = chunk_size

        gy, gx = torch.meshgrid(
            torch.linspace(0.0, 1.0, height),
            torch.linspace(0.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("grid", torch.stack([gx, gy], dim=-1))

        t = torch.linspace(0.0, 1.0, num_samples)
        b0 = (1.0 - t) ** 3
        b1 = 3.0 * ((1.0 - t) ** 2) * t
        b2 = 3.0 * (1.0 - t) * (t**2)
        b3 = t**3
        self.register_buffer("bernstein", torch.stack([b0, b1, b2, b3], dim=-1))
        self.smoothness = 0.6 / max(height, width)

    def forward(
        self,
        ctrl_pts: torch.Tensor,
        widths: torch.Tensor,
        opacities: torch.Tensor,
        smoothness: float | None = None,
    ) -> torch.Tensor:
        """Rasterize strokes into a white-background black-ink canvas.

        Args:
            ctrl_pts: Tensor of shape ``(N, 4, 2)`` in ``[0, 1]``.
            widths: Tensor of shape ``(N, 4)`` representing normalized radii.
            opacities: Tensor of shape ``(N,)`` in ``[0, 1]``.
            smoothness: Optional override for edge softness temperature.

        Returns:
            Canvas tensor of shape ``(H, W)`` where 1.0 is white and 0.0 is black.
        """
        tau = self.smoothness if smoothness is None else smoothness
        num_strokes = ctrl_pts.shape[0]
        pts = torch.einsum("mk,nkd->nmd", self.bernstein, ctrl_pts)
        radii = torch.einsum("mk,nk->nm", self.bernstein, widths)

        p0, p1 = pts[:, :-1, :], pts[:, 1:, :]
        r0, r1 = radii[:, :-1], radii[:, 1:]

        transmittance = torch.ones(
            (self.height, self.width),
            device=ctrl_pts.device,
            dtype=ctrl_pts.dtype,
        )

        for start in range(0, num_strokes, self.chunk_size):
            end = min(start + self.chunk_size, num_strokes)
            c_p0 = p0[start:end]
            c_p1 = p1[start:end]
            c_r0 = r0[start:end]
            c_r1 = r1[start:end]
            c_op = opacities[start:end]

            seg = c_p1 - c_p0
            seg_len_sq = (seg**2).sum(dim=-1).clamp(min=1e-12)

            diff = self.grid[:, :, None, None, :] - c_p0[None, None, :, :, :]
            dot = (diff * seg[None, None, :, :, :]).sum(dim=-1)
            u = (dot / seg_len_sq[None, None, :, :]).clamp(0.0, 1.0)

            proj = c_p0[None, None, :, :, :] + u[..., None] * seg[None, None, :, :, :]
            dist = torch.sqrt(
                ((self.grid[:, :, None, None, :] - proj) ** 2).sum(dim=-1) + 1e-8
            )
            interp_r = (1.0 - u) * c_r0[None, None, :, :] + u * c_r1[None, None, :, :]

            sdf, _ = (dist - interp_r).min(dim=-1)
            alpha = torch.sigmoid(-sdf / tau) * c_op[None, None, :]
            transmittance = transmittance * torch.prod(1.0 - alpha, dim=-1)

        return transmittance


class AABBCapsuleBezierRenderer(nn.Module):
    """Memory-efficient differentiable variable-width Bezier renderer using AABB ROI cropping.

    Uses convex-hull bounding-box slicing per stroke so VRAM scales with stroke
    area rather than ``O(H * W * N * S)``.
    """

    def __init__(
        self,
        height: int = 256,
        width: int = 256,
        num_samples: int = 40,
    ) -> None:
        """Initialize coordinate grid and Bernstein basis.

        Args:
            height: Canvas height in pixels.
            width: Canvas width in pixels.
            num_samples: Curve discretization density.
        """
        super().__init__()
        self.height = height
        self.width = width
        self.num_samples = num_samples

        gy, gx = torch.meshgrid(
            torch.linspace(0.0, 1.0, height),
            torch.linspace(0.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("grid", torch.stack([gx, gy], dim=-1))

        t = torch.linspace(0.0, 1.0, num_samples)
        b0 = (1.0 - t) ** 3
        b1 = 3.0 * ((1.0 - t) ** 2) * t
        b2 = 3.0 * (1.0 - t) * (t**2)
        b3 = t**3
        self.register_buffer("bernstein", torch.stack([b0, b1, b2, b3], dim=-1))
        self.base_smoothness = 0.6 / max(height, width)

    def forward(
        self,
        ctrl_pts: torch.Tensor,
        widths: torch.Tensor,
        opacities: torch.Tensor,
        smoothness: float | None = None,
    ) -> torch.Tensor:
        """Rasterize curves via per-stroke AABB ROI distance fields.

        Args:
            ctrl_pts: Tensor of shape ``(N, 4, 2)`` in ``[0, 1]``.
            widths: Tensor of shape ``(N, 4)`` normalized radii.
            opacities: Tensor of shape ``(N,)`` in ``[0, 1]``.
            smoothness: Optional edge softness override (for annealing).

        Returns:
            Canvas tensor of shape ``(H, W)`` in ``[0, 1]``.
        """
        tau = self.base_smoothness if smoothness is None else smoothness
        pts = torch.einsum("mk,nkd->nmd", self.bernstein, ctrl_pts)
        radii = torch.einsum("mk,nk->nm", self.bernstein, widths)

        p0, p1 = pts[:, :-1, :], pts[:, 1:, :]
        r0, r1 = radii[:, :-1], radii[:, 1:]

        # Accumulate log transmittance to keep compositing cleanly differentiable
        log_trans = torch.zeros(
            (self.height, self.width),
            device=ctrl_pts.device,
            dtype=ctrl_pts.dtype,
        )

        margin = 5.0 * tau
        n_strokes = ctrl_pts.shape[0]

        for i in range(n_strokes):
            c_pts = ctrl_pts[i]  # (4, 2)
            max_r = float(widths[i].detach().max().item()) + margin
            min_xy = c_pts.detach().min(dim=0).values
            max_xy = c_pts.detach().max(dim=0).values

            x0 = max(0, int(math.floor((float(min_xy[0].item()) - max_r) * (self.width - 1))))
            x1 = min(self.width, int(math.ceil((float(max_xy[0].item()) + max_r) * (self.width - 1))) + 1)
            y0 = max(0, int(math.floor((float(min_xy[1].item()) - max_r) * (self.height - 1))))
            y1 = min(self.height, int(math.ceil((float(max_xy[1].item()) + max_r) * (self.height - 1))) + 1)

            if x1 <= x0 or y1 <= y0:
                continue

            roi_grid = self.grid[y0:y1, x0:x1]  # (rh, rw, 2)
            sp0 = p0[i]  # (S, 2)
            sp1 = p1[i]  # (S, 2)
            sr0 = r0[i]  # (S,)
            sr1 = r1[i]  # (S,)

            seg = sp1 - sp0
            seg_len_sq = (seg**2).sum(dim=-1).clamp(min=1e-12)

            diff = roi_grid[:, :, None, :] - sp0[None, None, :, :]
            dot = (diff * seg[None, None, :, :]).sum(dim=-1)
            u = (dot / seg_len_sq[None, None, :]).clamp(0.0, 1.0)

            proj = sp0[None, None, :, :] + u[..., None] * seg[None, None, :, :]
            dist = torch.sqrt(
                ((roi_grid[:, :, None, :] - proj) ** 2).sum(dim=-1) + 1e-8
            )
            interp_r = (1.0 - u) * sr0[None, None, :] + u * sr1[None, None, :]

            sdf, _ = (dist - interp_r).min(dim=-1)
            alpha = torch.sigmoid(-sdf / tau) * opacities[i]
            roi_log = torch.log((1.0 - alpha).clamp(min=1e-6))

            # Place ROI contribution cleanly without in-place mutation of autograd leaf
            padded = F.pad(
                roi_log,
                (x0, self.width - x1, y0, self.height - y1),
                mode="constant",
                value=0.0,
            )
            log_trans = log_trans + padded

        return torch.exp(log_trans)


def _gaussian_kernel_1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Build a normalized 1D Gaussian kernel."""
    radius = max(1, int(math.ceil(2.5 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    return kernel / kernel.sum()


def gaussian_blur_2d(img: torch.Tensor, sigma: float) -> torch.Tensor:
    """Apply separable 2D Gaussian blur to a ``(H, W)`` tensor."""
    if sigma <= 0.0:
        return img
    k1d = _gaussian_kernel_1d(sigma, img.device, img.dtype)
    pad = k1d.numel() // 2
    x = img.unsqueeze(0).unsqueeze(0)
    x = F.pad(x, (pad, pad, 0, 0), mode="replicate")
    x = F.conv2d(x, k1d.view(1, 1, 1, -1))
    x = F.pad(x, (0, 0, pad, pad), mode="replicate")
    x = F.conv2d(x, k1d.view(1, 1, -1, 1))
    return x.squeeze(0).squeeze(0)


def multi_scale_pyramid_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    sigmas: tuple[float, ...] = (0.0, 2.0, 6.0, 14.0),
) -> torch.Tensor:
    """Compute multi-scale Gaussian pyramid MSE loss for sparse lineart.

    Large Gaussian sigmas create wide attraction basins so strokes far from the
    target receive informative gradients instead of collapsing their width.

    Args:
        pred: Predicted canvas tensor ``(H, W)``.
        target: Target canvas tensor ``(H, W)``.
        sigmas: Blur sigmas in pixels.

    Returns:
        Scalar multi-scale loss tensor.
    """
    total = torch.zeros((), device=pred.device, dtype=pred.dtype)
    weights = [1.0, 1.0, 1.5, 2.0][: len(sigmas)]
    for w, s in zip(weights, sigmas):
        bp = gaussian_blur_2d(pred, s)
        bt = gaussian_blur_2d(target, s)
        total = total + w * F.mse_loss(bp, bt)
    return total / sum(weights)


@dataclass
class H1VariantResult:
    """Result record for one optimization strategy in Hypothesis H1."""

    name: str
    loss_history: list[float]
    final_mse: float
    final_iou: float
    final_widths: list[float]
    gt_widths: list[float]
    width_mae: float
    elapsed_ms: float
    final_pts: list[list[float]]
    converged: bool


def _binary_iou(pred: torch.Tensor, target: torch.Tensor, thresh: float = 0.5) -> float:
    """Compute ink IoU (where values < thresh are ink)."""
    p_ink = pred < thresh
    t_ink = target < thresh
    inter = (p_ink & t_ink).sum().item()
    union = (p_ink | t_ink).sum().item()
    return float(inter / max(union, 1))


def run_h1_experiment(
    device: str | None = None,
    steps: int = 300,
    size: int = 256,
) -> dict[str, Any]:
    """Validate Hypothesis H1 on Turn 4's exact non-overlapping arch test case.

    Demonstrates why Turn 4's fixed-smoothness + pure MSE formulation collapses
    stroke width when curves do not overlap, and verifies that multi-scale
    Gaussian pyramid loss + smoothness annealing + logit parameterization
    recovers both control points and tapered widths accurately.

    Args:
        device: Torch device (``'cuda'`` or ``'cpu'``). Auto-detects if None.
        steps: Number of Adam optimization steps.
        size: Canvas resolution (square).

    Returns:
        Structured dictionary with full loss histories, metrics, and geometry.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    renderer_orig = OriginalTurn4BezierRenderer(height=size, width=size, num_samples=48).to(dev)
    renderer_aabb = AABBCapsuleBezierRenderer(height=size, width=size, num_samples=48).to(dev)

    with torch.no_grad():
        gt_pts = torch.tensor(
            [[[0.15, 0.80], [0.30, 0.15], [0.70, 0.15], [0.85, 0.80]]],
            device=dev,
        )
        gt_widths = torch.tensor([[0.001, 0.022, 0.022, 0.001]], device=dev)
        gt_op = torch.tensor([1.0], device=dev)
        target_img = renderer_orig(gt_pts, gt_widths, gt_op)

    init_pts_val = [[[0.20, 0.50], [0.40, 0.60], [0.60, 0.60], [0.80, 0.50]]]

    # --- Variant A: Exact Turn 4 original ---
    t0 = time.perf_counter()
    pred_pts_a = nn.Parameter(torch.tensor(init_pts_val, device=dev))
    pred_w_a = nn.Parameter(torch.full((1, 4), 0.008, device=dev))
    opt_a = torch.optim.Adam(
        [{"params": [pred_pts_a], "lr": 0.01}, {"params": [pred_w_a], "lr": 0.001}]
    )
    hist_a: list[float] = []
    for step in range(steps + 1):
        opt_a.zero_grad()
        c_pts = pred_pts_a.clamp(0.0, 1.0)
        c_w = pred_w_a.clamp(0.0005, 0.05)
        out_a = renderer_orig(c_pts, c_w, gt_op)
        loss_a = F.mse_loss(out_a, target_img)
        if step % 10 == 0:
            hist_a.append(round(float(loss_a.item()), 6))
        if step < steps:
            loss_a.backward()
            opt_a.step()
    elapsed_a = (time.perf_counter() - t0) * 1000.0
    with torch.no_grad():
        final_pts_a = pred_pts_a.clamp(0.0, 1.0)
        final_w_a = pred_w_a.clamp(0.0005, 0.05)
        final_img_a = renderer_orig(final_pts_a, final_w_a, gt_op)
        final_mse_a = float(F.mse_loss(final_img_a, target_img).item())
        final_iou_a = _binary_iou(final_img_a, target_img)
        w_mae_a = float((final_w_a - gt_widths).abs().mean().item())

    # --- Variant B: Multi-scale Gaussian Pyramid + Smoothness Annealing + Logit Param ---
    t1 = time.perf_counter()
    init_pts_t = torch.tensor(init_pts_val, device=dev).clamp(1e-4, 1.0 - 1e-4)
    raw_pts_b = nn.Parameter(torch.logit(init_pts_t))
    w_min, w_max = 0.0005, 0.05
    init_w_norm = torch.full((1, 4), (0.008 - w_min) / (w_max - w_min), device=dev)
    raw_w_b = nn.Parameter(torch.logit(init_w_norm.clamp(1e-4, 1.0 - 1e-4)))
    opt_b = torch.optim.Adam(
        [{"params": [raw_pts_b], "lr": 0.08}, {"params": [raw_w_b], "lr": 0.04}]
    )
    hist_b: list[float] = []
    tau_start = 0.035
    tau_end = renderer_aabb.base_smoothness
    for step in range(steps + 1):
        opt_b.zero_grad()
        progress = step / max(steps, 1)
        tau = tau_start * ((tau_end / tau_start) ** min(progress * 1.4, 1.0))
        c_pts = torch.sigmoid(raw_pts_b)
        c_w = w_min + (w_max - w_min) * torch.sigmoid(raw_w_b)
        out_b = renderer_aabb(c_pts, c_w, gt_op, smoothness=tau)
        loss_b = multi_scale_pyramid_loss(out_b, target_img)
        if step % 10 == 0:
            with torch.no_grad():
                sharp_b = renderer_orig(c_pts, c_w, gt_op)
                hist_b.append(round(float(F.mse_loss(sharp_b, target_img).item()), 6))
        if step < steps:
            loss_b.backward()
            opt_b.step()
    elapsed_b = (time.perf_counter() - t1) * 1000.0
    with torch.no_grad():
        final_pts_b = torch.sigmoid(raw_pts_b)
        final_w_b = w_min + (w_max - w_min) * torch.sigmoid(raw_w_b)
        final_img_b = renderer_orig(final_pts_b, final_w_b, gt_op)
        final_mse_b = float(F.mse_loss(final_img_b, target_img).item())
        final_iou_b = _binary_iou(final_img_b, target_img)
        w_mae_b = float((final_w_b - gt_widths).abs().mean().item())

    return {
        "device": str(dev),
        "steps": steps,
        "resolution": size,
        "gt_pts": gt_pts[0].detach().cpu().tolist(),
        "gt_widths": [round(x, 5) for x in gt_widths[0].detach().cpu().tolist()],
        "init_pts": init_pts_val[0],
        "turn4_original": H1VariantResult(
            name="Turn 4 Original (Fixed Smoothness + Pure MSE)",
            loss_history=hist_a,
            final_mse=round(final_mse_a, 6),
            final_iou=round(final_iou_a, 4),
            final_widths=[round(x, 5) for x in final_w_a[0].detach().cpu().tolist()],
            gt_widths=[round(x, 5) for x in gt_widths[0].detach().cpu().tolist()],
            width_mae=round(w_mae_a, 5),
            elapsed_ms=round(elapsed_a, 1),
            final_pts=[[round(c, 4) for c in p] for p in final_pts_a[0].detach().cpu().tolist()],
            converged=final_iou_a > 0.75,
        ).__dict__,
        "proposed_fix": H1VariantResult(
            name="Proposed Fix (Multi-Scale Pyramid + Annealed AABB SDF)",
            loss_history=hist_b,
            final_mse=round(final_mse_b, 6),
            final_iou=round(final_iou_b, 4),
            final_widths=[round(x, 5) for x in final_w_b[0].detach().cpu().tolist()],
            gt_widths=[round(x, 5) for x in gt_widths[0].detach().cpu().tolist()],
            width_mae=round(w_mae_b, 5),
            elapsed_ms=round(elapsed_b, 1),
            final_pts=[[round(c, 4) for c in p] for p in final_pts_b[0].detach().cpu().tolist()],
            converged=final_iou_b > 0.75,
        ).__dict__,
    }


def optimize_random_curves_baseline(
    target_ink_mask: torch.Tensor,
    num_curves: int = 40,
    steps: int = 120,
    render_size: int = 128,
    device: str | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Run Baseline A: random-initialized differentiable curve optimization.

    Used in Hypothesis H2 ablation to compare pure random-init differentiable
    curve optimization against our Topology-First hybrid pipeline.

    Args:
        target_ink_mask: Float tensor ``(H, W)`` where 1.0 = ink, 0.0 = white.
        num_curves: Number of random cubic Bezier curves to optimize.
        steps: Optimization iterations.
        render_size: Internal rendering resolution for tractability.
        device: Torch device.

    Returns:
        Tuple of ``(list of stroke dicts in [0,1] coords, elapsed_ms)``.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    t0 = time.perf_counter()

    # Convert ink mask (1=ink) -> white-bg canvas (0=ink, 1=white)
    target_small = F.interpolate(
        (1.0 - target_ink_mask).unsqueeze(0).unsqueeze(0).to(dev),
        size=(render_size, render_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)

    renderer = AABBCapsuleBezierRenderer(height=render_size, width=render_size, num_samples=20).to(dev)
    torch.manual_seed(42)

    # Sample random centers biased toward ink pixels so baseline has a fair chance
    ink_coords = torch.nonzero(target_small < 0.7, as_tuple=False).float()
    if ink_coords.shape[0] >= num_curves:
        idx = torch.randperm(ink_coords.shape[0], device=dev)[:num_curves]
        centers = torch.stack(
            [ink_coords[idx, 1] / render_size, ink_coords[idx, 0] / render_size], dim=-1
        )
    else:
        centers = torch.rand((num_curves, 2), device=dev) * 0.8 + 0.1

    offsets = (torch.rand((num_curves, 4, 2), device=dev) - 0.5) * 0.16
    init_pts = (centers[:, None, :] + offsets).clamp(0.02, 0.98)
    raw_pts = nn.Parameter(torch.logit(init_pts))
    w_min, w_max = 0.002, 0.022
    raw_w = nn.Parameter(torch.full((num_curves, 4), -1.2, device=dev))
    opacities = torch.ones((num_curves,), device=dev)

    opt = torch.optim.Adam(
        [{"params": [raw_pts], "lr": 0.06}, {"params": [raw_w], "lr": 0.03}]
    )
    tau_start, tau_end = 0.025, renderer.base_smoothness
    for step in range(steps):
        opt.zero_grad()
        prog = step / max(steps - 1, 1)
        tau = tau_start * ((tau_end / tau_start) ** prog)
        pts = torch.sigmoid(raw_pts)
        ws = w_min + (w_max - w_min) * torch.sigmoid(raw_w)
        rendered = renderer(pts, ws, opacities, smoothness=tau)
        loss = multi_scale_pyramid_loss(rendered, target_small, sigmas=(0.0, 2.0, 5.0))
        loss.backward()
        opt.step()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    with torch.no_grad():
        pts_np = torch.sigmoid(raw_pts).detach().cpu().numpy()
        w_np = (w_min + (w_max - w_min) * torch.sigmoid(raw_w)).detach().cpu().numpy()

    strokes: list[dict[str, Any]] = []
    for i in range(num_curves):
        strokes.append(
            {
                "id": f"rand_{i}",
                "segments": [
                    {
                        "p0": [float(pts_np[i, 0, 0]), float(pts_np[i, 0, 1])],
                        "p1": [float(pts_np[i, 1, 0]), float(pts_np[i, 1, 1])],
                        "p2": [float(pts_np[i, 2, 0]), float(pts_np[i, 2, 1])],
                        "p3": [float(pts_np[i, 3, 0]), float(pts_np[i, 3, 1])],
                        "widths": [float(x) for x in w_np[i]],
                    }
                ],
                "tier": 2,
                "is_closed": False,
            }
        )
    return strokes, round(elapsed_ms, 1)
