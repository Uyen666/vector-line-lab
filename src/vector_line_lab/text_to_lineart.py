"""Local GPU Text-to-Lineart engine supporting Animagine XL 4.0 (SDXL) and SD-Turbo.

Supports safe 8 GB VRAM model switching (automatic GPU cache release and SDXL
CPU offloading), Danbooru-tag conditioning for crisp Japanese anime lineart,
and a deterministic procedural benchmark generator for unit tests.
"""

from __future__ import annotations

import base64
import gc
import io
import re
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "animagine-xl-4.0": {
        "repo_id": "cagliostrolab/animagine-xl-4.0",
        "label": "Animagine XL 4.0（精細日系動漫 · SDXL）",
        "family": "sdxl",
        "default_steps": 18,
        "guidance_scale": 5.5,
        "gen_size": 832,
        "out_size": 640,
    },
    "sd-turbo": {
        "repo_id": "stabilityai/sd-turbo",
        "label": "SD-Turbo（極速預覽 · 4 步）",
        "family": "sd_turbo",
        "default_steps": 4,
        "guidance_scale": 0.0,
        "gen_size": 512,
        "out_size": 512,
    },
}

# Lightweight bilingual phrase hints for common Chinese illustration prompts
_ZH_TO_EN_HINTS: list[tuple[str, str]] = [
    ("黑髮紫挑染貓娘", "1girl, cat girl, cat ears, black hair, purple streaks, multicolored hair"),
    ("貓娘", "1girl, solo, cat girl, cat ears, anime girl"),
    ("猫娘", "1girl, solo, cat girl, cat ears, anime girl"),
    ("少女", "1girl, solo, anime girl"),
    ("女孩", "1girl, solo, anime girl"),
    ("男孩", "1boy, solo, anime boy"),
    ("頭像", "portrait, upper body, close-up face, looking at viewer"),
    ("头像", "portrait, upper body, close-up face, looking at viewer"),
    ("全身", "full body, standing"),
    ("半身", "upper body"),
    ("耳機", "headphones"),
    ("耳机", "headphones"),
    ("武士刀", "katana, sword"),
    ("櫻花", "cherry blossoms, sakura petals"),
    ("樱花", "cherry blossoms, sakura petals"),
    ("柴犬", "shiba inu, cute dog"),
    ("貓咪", "cute cat"),
    ("貓", "cat"),
    ("猫", "cat"),
    ("狗", "dog"),
    ("狐狸", "fox, fox ears, fox spirit"),
    ("龍", "dragon"),
    ("龙", "dragon"),
    ("玫瑰", "rose flower"),
    ("花", "flower"),
    ("蝴蝶", "butterfly"),
    ("城堡", "fantasy castle"),
    ("咖啡杯", "coffee cup"),
    ("機器人", "mecha, robot"),
    ("机器人", "mecha, robot"),
    ("賽博龐克", "cyberpunk, futuristic"),
    ("賽博", "cyberpunk"),
    ("微笑", "gentle smile"),
    ("長髮", "long hair"),
    ("短髮", "short hair"),
    ("雙馬尾", "twintails"),
    ("水手服", "sailor uniform, school uniform"),
    ("和服", "kimono"),
    ("眼鏡", "glasses"),
    ("帽子", "hat"),
    ("屋頂", "rooftop"),
    ("月亮", "crescent moon"),
]


def normalize_prompt_to_lineart(
    user_prompt: str,
    style: str = "anime",
    model_key: str = "animagine-xl-4.0",
) -> tuple[str, str, str]:
    """Convert raw user text (EN or ZH) into positive and negative lineart prompts.

    Args:
        user_prompt: Raw text prompt from user.
        style: Style preset (``'anime'``, ``'botanical'``, ``'logo'``, ``'sketch'``).
        model_key: Target model key from ``MODEL_REGISTRY``.

    Returns:
        Tuple of ``(translated_subject, positive_prompt, negative_prompt)``.
    """
    subject = user_prompt.strip()
    if re.search(r"[\u4e00-\u9fff]", subject):
        matched: list[str] = []
        remainder = subject
        for zh, en in _ZH_TO_EN_HINTS:
            if zh in remainder:
                matched.append(en)
                remainder = remainder.replace(zh, " ")
        ascii_parts = re.findall(r"[A-Za-z0-9][A-Za-z0-9 ,\-]*", remainder)
        parts = matched + [p.strip() for p in ascii_parts if p.strip()]
        subject = ", ".join(parts) if parts else "1girl, solo, cute anime character portrait"

    family = MODEL_REGISTRY.get(model_key, MODEL_REGISTRY["sd-turbo"])["family"]

    if family == "sdxl":
        # Danbooru-tag optimized prompts for Animagine XL 4.0 clean Japanese anime lineart
        style_tags = {
            "anime": (
                f"{subject}, monochrome, lineart, white background, simple background, "
                "clean ink lines, crisp outlines, anime coloring page, no shading, "
                "masterpiece, high score, great score, absurdres"
            ),
            "botanical": (
                f"{subject}, monochrome, lineart, botanical illustration, white background, "
                "clean fine ink lines, simple background, no shading, masterpiece, high score"
            ),
            "logo": (
                f"{subject}, monochrome, lineart, minimalist vector emblem, white background, "
                "bold clean outlines, simple geometric curves, no shading, high contrast"
            ),
            "sketch": (
                f"{subject}, monochrome, lineart, manga ink drawing, white background, "
                "expressive tapered brush lines, clean linework, no screentone, masterpiece, high score"
            ),
        }
        negative = (
            "color, colored, greyscale, shading, soft shading, cel shading, screentone, "
            "hatching, crosshatching, gradient, dark background, complex background, "
            "sketchy, messy lines, blurry, lowres, bad anatomy, bad hands, extra digits, "
            "text, watermark, signature, username, worst quality, low quality, jpeg artifacts"
        )
        return subject, style_tags.get(style, style_tags["anime"]), negative

    style_templates = {
        "anime": (
            f"clean black and white anime line art of {subject}, "
            "monochrome ink contour drawing on pure white background, "
            "crisp bold variable-width ink lines, zero shading, no gray tone, "
            "coloring book lineart, centered composition, studio ghibli and manga ink style"
        ),
        "botanical": (
            f"clean black and white botanical ink line art of {subject}, "
            "crisp continuous black outlines on pure white background, "
            "minimalist technical illustration, no shading, no hatching, centered"
        ),
        "logo": (
            f"minimalist black and white vector emblem line art of {subject}, "
            "clean geometric curves on pure white background, bold ink outlines, "
            "flat monochrome logo design, no gradients, no shading"
        ),
        "sketch": (
            f"clean black and white comic ink sketch of {subject}, "
            "expressive tapered brush pen lines on pure white background, "
            "no screentone, no gray wash, clean linework"
        ),
    }
    return subject, style_templates.get(style, style_templates["anime"]), ""


def postprocess_to_clean_lineart(image_rgb: np.ndarray, mode: str = "ink") -> np.ndarray:
    """Clean diffusion raster output into high-contrast black-on-white lineart.

    Args:
        image_rgb: Raw RGB uint8 output from diffusion model.
        mode: ``'ink'`` (preserves solid fills + dark lines) or ``'xdog'``
            (extracts clean contour edges even if diffusion added shading).

    Returns:
        Cleaned RGB uint8 lineart image on pure white background.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    smooth = cv2.bilateralFilter(gray, d=5, sigmaColor=38, sigmaSpace=38)

    if mode == "xdog":
        g1 = cv2.GaussianBlur(smooth.astype(np.float32), (0, 0), sigmaX=0.85)
        g2 = cv2.GaussianBlur(smooth.astype(np.float32), (0, 0), sigmaX=2.1)
        dog = g1 - 0.96 * g2
        out = np.where(dog < -3.0, 15, 255).astype(np.uint8)
        out = np.minimum(out, np.where(smooth < 52, 15, 255).astype(np.uint8))
    else:
        bg = cv2.GaussianBlur(smooth, (0, 0), sigmaX=21.0)
        rel = np.clip(
            (smooth.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 255.0,
            0,
            255,
        )
        stretched = np.clip((rel - 145.0) * (255.0 / 90.0), 0, 255).astype(np.uint8)
        out = np.minimum(stretched, np.where(smooth < 88, smooth, 255).astype(np.uint8))

    return cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)


def encode_rgb_png_base64(image_rgb: np.ndarray) -> str:
    """Encode an RGB uint8 numpy array to a data-URI PNG string."""
    pil_img = Image.fromarray(image_rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def generate_procedural_benchmark_lineart(size: int = 512) -> np.ndarray:
    """Create a deterministic benchmark anime-inspired lineart with known edge cases.

    Contains tapered variable-width curves, X/T junctions, deliberate 5-8px
    micro-gaps (to test gap closing), and solid black pupil fills (to test
    solid-fill separation).

    Args:
        size: Output square resolution in pixels.

    Returns:
        Clean RGB uint8 lineart image ``(size, size, 3)``.
    """
    canvas = np.full((size, size), 255, dtype=np.uint8)
    s = size / 512.0

    def draw_tapered_cubic(
        pts_norm: list[tuple[float, float]],
        r_profile: tuple[float, float, float, float],
        steps: int = 90,
    ) -> None:
        p = np.array(pts_norm, dtype=np.float32) * size
        t = np.linspace(0.0, 1.0, steps)[:, None]
        omt = 1.0 - t
        curve = (omt**3) * p[0] + 3 * (omt**2) * t * p[1] + 3 * omt * (t**2) * p[2] + (t**3) * p[3]
        t1 = t[:, 0]
        omt1 = 1.0 - t1
        r = (
            (omt1**3) * r_profile[0]
            + 3 * (omt1**2) * t1 * r_profile[1]
            + 3 * omt1 * (t1**2) * r_profile[2]
            + (t1**3) * r_profile[3]
        ) * s
        for i in range(steps - 1):
            a = (int(round(curve[i, 0])), int(round(curve[i, 1])))
            b = (int(round(curve[i + 1, 0])), int(round(curve[i + 1, 1])))
            cv2.line(canvas, a, b, 0, thickness=max(1, int(round(r[i] * 2.0))), lineType=cv2.LINE_AA)

    draw_tapered_cubic([(0.24, 0.44), (0.25, 0.66), (0.37, 0.77), (0.492, 0.80)], (2.2, 3.8, 3.2, 1.2))
    draw_tapered_cubic([(0.76, 0.44), (0.75, 0.66), (0.63, 0.77), (0.508, 0.80)], (2.2, 3.8, 3.2, 1.2))
    draw_tapered_cubic([(0.24, 0.44), (0.27, 0.22), (0.73, 0.22), (0.76, 0.44)], (2.2, 3.6, 3.6, 2.2))

    draw_tapered_cubic([(0.26, 0.34), (0.20, 0.20), (0.22, 0.12), (0.24, 0.11)], (2.4, 3.8, 3.0, 1.4))
    draw_tapered_cubic([(0.24, 0.11), (0.32, 0.15), (0.38, 0.21), (0.42, 0.26)], (1.4, 3.2, 3.2, 2.0))
    draw_tapered_cubic([(0.74, 0.34), (0.80, 0.20), (0.78, 0.12), (0.76, 0.11)], (2.4, 3.8, 3.0, 1.4))
    draw_tapered_cubic([(0.76, 0.11), (0.68, 0.15), (0.62, 0.21), (0.58, 0.26)], (1.4, 3.2, 3.2, 2.0))

    draw_tapered_cubic([(0.34, 0.26), (0.31, 0.38), (0.34, 0.48), (0.37, 0.53)], (2.0, 3.2, 2.6, 0.9))
    draw_tapered_cubic([(0.48, 0.25), (0.45, 0.38), (0.49, 0.47), (0.52, 0.52)], (2.2, 3.4, 2.5, 0.9))
    draw_tapered_cubic([(0.63, 0.26), (0.67, 0.38), (0.65, 0.47), (0.62, 0.52)], (2.0, 3.2, 2.5, 0.9))

    draw_tapered_cubic([(0.32, 0.55), (0.37, 0.50), (0.43, 0.51), (0.46, 0.56)], (1.2, 4.4, 4.0, 1.4))
    draw_tapered_cubic([(0.34, 0.61), (0.39, 0.63), (0.43, 0.62), (0.45, 0.60)], (0.9, 1.8, 1.6, 0.9))
    draw_tapered_cubic([(0.68, 0.55), (0.63, 0.50), (0.57, 0.51), (0.54, 0.56)], (1.2, 4.4, 4.0, 1.4))
    draw_tapered_cubic([(0.66, 0.61), (0.61, 0.63), (0.57, 0.62), (0.55, 0.60)], (0.9, 1.8, 1.6, 0.9))

    cv2.circle(canvas, (int(0.40 * size), int(0.57 * size)), int(14 * s), 0, -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (int(0.60 * size), int(0.57 * size)), int(14 * s), 0, -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (int(0.39 * size), int(0.555 * size)), int(4 * s), 255, -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (int(0.59 * size), int(0.555 * size)), int(4 * s), 255, -1, lineType=cv2.LINE_AA)

    draw_tapered_cubic([(0.46, 0.70), (0.49, 0.73), (0.51, 0.73), (0.54, 0.70)], (1.0, 2.2, 2.2, 1.0))
    draw_tapered_cubic([(0.36, 0.79), (0.42, 0.88), (0.58, 0.88), (0.64, 0.79)], (2.0, 3.6, 3.6, 2.0))
    draw_tapered_cubic([(0.30, 0.92), (0.37, 0.84), (0.63, 0.84), (0.70, 0.92)], (2.0, 3.4, 3.4, 2.0))

    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)


class LocalTextToLineartEngine:
    """Multi-model local GPU Text-to-Lineart engine with 8 GB VRAM memory management."""

    def __init__(self, default_model_key: str = "animagine-xl-4.0") -> None:
        self.default_model_key = default_model_key
        self._active_key: str | None = None
        self._pipe: Any | None = None
        self._device: str = "cpu"

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    @property
    def active_model_key(self) -> str:
        return self._active_key or self.default_model_key

    def _unload_current(self) -> None:
        """Release the currently loaded pipeline from GPU VRAM cleanly."""
        if self._pipe is not None:
            import torch

            del self._pipe
            self._pipe = None
            self._active_key = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def ensure_loaded(self, model_key: str | None = None) -> dict[str, Any]:
        """Load the requested model on CUDA, unloading any previous model first."""
        key = model_key if model_key in MODEL_REGISTRY else self.default_model_key
        spec = MODEL_REGISTRY[key]
        if self._pipe is not None and self._active_key == key:
            return spec

        self._unload_current()

        import torch
        from diffusers import (
            AutoPipelineForText2Image,
            DiffusionPipeline,
            EulerAncestralDiscreteScheduler,
        )

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self._device == "cuda" else torch.float32

        if spec["family"] == "sdxl":
            pipe = DiffusionPipeline.from_pretrained(
                spec["repo_id"],
                dtype=dtype,
                use_safetensors=True,
            )
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
            if self._device == "cuda":
                # Keeps peak VRAM ~5.5 GB on 8 GB RTX 5070 Laptop GPU
                pipe.enable_model_cpu_offload()
                if hasattr(pipe, "enable_vae_slicing"):
                    pipe.enable_vae_slicing()
                if hasattr(pipe, "enable_vae_tiling"):
                    pipe.enable_vae_tiling()
        else:
            kwargs: dict[str, Any] = {"dtype": dtype}
            if self._device == "cuda":
                kwargs["variant"] = "fp16"
            pipe = AutoPipelineForText2Image.from_pretrained(spec["repo_id"], **kwargs)
            pipe = pipe.to(self._device)

        if hasattr(pipe, "set_progress_bar_config"):
            pipe.set_progress_bar_config(disable=True)

        self._pipe = pipe
        self._active_key = key
        return spec

    def generate(
        self,
        prompt: str,
        style: str = "anime",
        seed: int = 42,
        steps: int | None = None,
        clean_mode: str = "ink",
        model_key: str = "animagine-xl-4.0",
    ) -> dict[str, Any]:
        """Generate a clean black-and-white lineart image from text.

        Args:
            prompt: Text description of what to draw.
            style: Style preset (``'anime'``, ``'botanical'``, ``'logo'``, ``'sketch'``).
            seed: Random seed for reproducibility.
            steps: Inference steps (uses model default if None).
            clean_mode: Post-processing mode (``'ink'`` or ``'xdog'``).
            model_key: Model key from ``MODEL_REGISTRY``.

        Returns:
            Dict containing raw RGB image, cleaned RGB lineart, prompt metadata,
            and timing information.
        """
        import torch

        spec = self.ensure_loaded(model_key)
        subject, full_prompt, neg_prompt = normalize_prompt_to_lineart(
            prompt, style=style, model_key=self.active_model_key
        )
        n_steps = int(steps) if steps is not None else int(spec["default_steps"])
        gen_size = int(spec["gen_size"])
        out_size = int(spec["out_size"])

        t0 = time.perf_counter()
        # Use CPU generator for CPU-offloaded SDXL pipelines for deterministic cross-device seeding
        gen_device = "cpu" if spec["family"] == "sdxl" else self._device
        generator = torch.Generator(device=gen_device).manual_seed(int(seed))

        call_kwargs: dict[str, Any] = {
            "prompt": full_prompt,
            "num_inference_steps": max(1, min(n_steps, 40)),
            "guidance_scale": float(spec["guidance_scale"]),
            "width": gen_size,
            "height": gen_size,
            "generator": generator,
        }
        if neg_prompt:
            call_kwargs["negative_prompt"] = neg_prompt

        result = self._pipe(**call_kwargs)
        gen_ms = (time.perf_counter() - t0) * 1000.0

        pil_img = result.images[0].convert("RGB")
        if out_size != gen_size:
            pil_img = pil_img.resize((out_size, out_size), Image.Resampling.LANCZOS)

        raw_rgb = np.array(pil_img)
        cleaned_rgb = postprocess_to_clean_lineart(raw_rgb, mode=clean_mode)
        return {
            "raw_rgb": raw_rgb,
            "cleaned_rgb": cleaned_rgb,
            "translated_subject": subject,
            "full_prompt": full_prompt,
            "generation_ms": round(gen_ms, 1),
            "device": self._device,
            "model_key": self.active_model_key,
            "model_id": spec["repo_id"],
        }

    def generate_img2img(
        self,
        init_rgb: np.ndarray,
        prompt: str,
        strength: float = 0.65,
        style: str = "anime",
        seed: int = 42,
        steps: int | None = None,
        clean_mode: str = "ink",
        model_key: str = "sd-turbo",
    ) -> dict[str, Any]:
        """Re-imagine an evolving vector canvas via Img2Img sharing loaded pipeline weights.

        Uses ``AutoPipelineForImage2Image.from_pipe`` so zero duplicate VRAM is
        allocated when switching between Txt2Img and Img2Img on the same model.

        Args:
            init_rgb: Rasterized current vector canvas ``(H, W, 3)`` uint8.
            prompt: User text prompt.
            strength: Denoising strength in ``(0.15, 0.98]``.
            style: Style preset.
            seed: Random seed.
            steps: Inference steps (auto-scaled so ``int(steps * strength) >= 1``).
            clean_mode: Post-processing mode.
            model_key: Target model key.

        Returns:
            Dict containing raw RGB, cleaned RGB lineart, and timing metadata.
        """
        import torch
        from diffusers import AutoPipelineForImage2Image

        spec = self.ensure_loaded(model_key)
        subject, full_prompt, neg_prompt = normalize_prompt_to_lineart(
            prompt, style=style, model_key=self.active_model_key
        )
        eff_strength = max(0.2, min(float(strength), 0.96))
        base_steps = int(steps) if steps is not None else int(spec["default_steps"])
        # Ensure diffusers img2img executes at least 2 denoising steps (especially for sd-turbo)
        min_steps = max(2, int(np.ceil(2.0 / eff_strength))) if spec["family"] == "sd_turbo" else 8
        n_steps = max(min_steps, base_steps)
        gen_size = int(spec["gen_size"])
        out_size = int(spec["out_size"])

        init_pil = Image.fromarray(init_rgb).convert("RGB").resize(
            (gen_size, gen_size), Image.Resampling.LANCZOS
        )

        # Share components zero-copy from already loaded txt2img pipeline
        img2img_pipe = AutoPipelineForImage2Image.from_pipe(self._pipe)
        if hasattr(img2img_pipe, "set_progress_bar_config"):
            img2img_pipe.set_progress_bar_config(disable=True)

        t0 = time.perf_counter()
        gen_device = "cpu" if spec["family"] == "sdxl" else self._device
        generator = torch.Generator(device=gen_device).manual_seed(int(seed))

        call_kwargs: dict[str, Any] = {
            "prompt": full_prompt,
            "image": init_pil,
            "strength": eff_strength,
            "num_inference_steps": min(n_steps, 35),
            "guidance_scale": float(spec["guidance_scale"]),
            "generator": generator,
        }
        if neg_prompt:
            call_kwargs["negative_prompt"] = neg_prompt

        result = img2img_pipe(**call_kwargs)
        gen_ms = (time.perf_counter() - t0) * 1000.0

        pil_img = result.images[0].convert("RGB")
        if out_size != gen_size:
            pil_img = pil_img.resize((out_size, out_size), Image.Resampling.LANCZOS)

        raw_rgb = np.array(pil_img)
        cleaned_rgb = postprocess_to_clean_lineart(raw_rgb, mode=clean_mode)
        return {
            "raw_rgb": raw_rgb,
            "cleaned_rgb": cleaned_rgb,
            "translated_subject": subject,
            "full_prompt": full_prompt,
            "generation_ms": round(gen_ms, 1),
            "device": self._device,
            "model_key": self.active_model_key,
            "model_id": spec["repo_id"],
        }
