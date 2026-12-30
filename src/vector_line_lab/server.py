"""FastAPI server for VectorLineLab interactive Text-to-Clean-Vector-Lineart Web UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .evolution_engine import run_evolution_round
from .experiments import run_all_experiments
from .text_to_lineart import (
    MODEL_REGISTRY,
    LocalTextToLineartEngine,
    encode_rgb_png_base64,
    generate_procedural_benchmark_lineart,
)
from .vector_pipeline import PipelineConfig, export_dual_svg, vectorize_lineart
from .video_exporter import render_process_video_bytes

ROOT_DIR = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT_DIR / "web"
REPORT_PATH = ROOT_DIR / "experiments_report.json"

app = FastAPI(title="VectorLineLab API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = LocalTextToLineartEngine(default_model_key="animagine-xl-4.0")
_cached_report: dict[str, Any] | None = None


class GenerateRequest(BaseModel):
    """Request payload for end-to-end Text-to-Vector-Lineart generation."""

    prompt: str = Field(..., min_length=1, max_length=300)
    model_key: str = Field(default="animagine-xl-4.0")
    style: str = Field(default="anime")
    seed: int = Field(default=42, ge=0, le=999999)
    steps: int = Field(default=18, ge=1, le=35)
    clean_mode: str = Field(default="ink")
    gap_close_radius_px: float = Field(default=12.0, ge=0.0, le=28.0)
    fit_tolerance_px: float = Field(default=1.6, ge=0.6, le=4.0)
    max_stroke_radius_px: float = Field(default=9.0, ge=3.0, le=20.0)
    use_benchmark: bool = Field(default=False)


class ExportSVGRequest(BaseModel):
    """Payload for exporting live-edited strokes back into SVG."""

    strokes: list[dict[str, Any]]
    solid_fills: list[list[list[float]]] = Field(default_factory=list)
    construction_guides: list[dict[str, Any]] = Field(default_factory=list)
    rough_strokes: list[dict[str, Any]] = Field(default_factory=list)
    width: int = 512
    height: int = 512
    mode: str = Field(default="envelope")


class ExportVideoRequest(BaseModel):
    """Payload for server-side HD MP4/WebM export of the 4-stage vector process."""

    strokes: list[dict[str, Any]]
    construction_guides: list[dict[str, Any]] = Field(default_factory=list)
    rough_strokes: list[dict[str, Any]] = Field(default_factory=list)
    solid_fills: list[list[list[float]]] = Field(default_factory=list)
    video_format: str = Field(default="mp4")
    size: int = Field(default=768, ge=384, le=1024)
    fps: int = Field(default=30, ge=15, le=60)
    duration_sec: float = Field(default=8.0, ge=3.0, le=25.0)
    keep_draft: bool = Field(default=False)


class EvolutionStepRequest(BaseModel):
    """Payload for executing one causal round of ESVE (supports user mid-round edits)."""

    prompt: str = Field(..., min_length=1, max_length=300)
    round_idx: int = Field(default=1, ge=1, le=4)
    prev_strokes: list[dict[str, Any]] = Field(default_factory=list)
    prev_solid_fills: list[list[list[float]]] = Field(default_factory=list)
    model_key: str = Field(default="animagine-xl-4.0")
    style: str = Field(default="anime")
    seed: int = Field(default=42, ge=0, le=999999)
    num_futures: int = Field(default=2, ge=2, le=4)
    clean_mode: str = Field(default="ink")


class EvolutionRunAllRequest(BaseModel):
    """Payload for running all 4 causal ESVE rounds sequentially from a blank canvas."""

    prompt: str = Field(..., min_length=1, max_length=300)
    model_key: str = Field(default="animagine-xl-4.0")
    style: str = Field(default="anime")
    seed: int = Field(default=42, ge=0, le=999999)
    num_futures: int = Field(default=2, ge=2, le=4)
    clean_mode: str = Field(default="ink")


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return server, GPU, and available model readiness status."""
    import shutil
    import torch

    return {
        "status": "ok",
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "active_model_key": engine.active_model_key,
        "model_loaded": engine.is_loaded,
        "ffmpeg_available": bool(shutil.which("ffmpeg")),
        "models": {
            k: {"label": v["label"], "default_steps": v["default_steps"], "repo_id": v["repo_id"]}
            for k, v in MODEL_REGISTRY.items()
        },
    }


@app.get("/api/experiments")
def get_experiments(refresh: bool = False) -> dict[str, Any]:
    """Return cached or freshly executed H1/H2/H3 validation benchmark results."""
    global _cached_report
    if not refresh and _cached_report is not None:
        return _cached_report
    if not refresh and REPORT_PATH.exists():
        _cached_report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        return _cached_report
    _cached_report = run_all_experiments(REPORT_PATH)
    return _cached_report


@app.post("/api/generate")
def generate_vector_lineart(req: GenerateRequest) -> dict[str, Any]:
    """Generate clean variable-width vector lineart from scratch from a text prompt."""
    cfg = PipelineConfig(
        max_stroke_radius_px=req.max_stroke_radius_px,
        gap_close_radius_px=req.gap_close_radius_px,
        fit_tolerance_px=req.fit_tolerance_px,
    )

    if req.use_benchmark:
        cleaned_rgb = generate_procedural_benchmark_lineart(size=512)
        gen_info = {
            "raw_rgb": cleaned_rgb,
            "cleaned_rgb": cleaned_rgb,
            "translated_subject": "benchmark_mascot",
            "full_prompt": "Deterministic Procedural Benchmark Lineart",
            "generation_ms": 0.0,
            "device": "procedural",
            "model_id": "procedural-benchmark",
        }
    else:
        try:
            gen_info = engine.generate(
                prompt=req.prompt,
                style=req.style,
                seed=req.seed,
                steps=req.steps,
                clean_mode=req.clean_mode,
                model_key=req.model_key,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc

    vec = vectorize_lineart(gen_info["cleaned_rgb"], config=cfg)

    return {
        "prompt": req.prompt,
        "translated_subject": gen_info["translated_subject"],
        "full_prompt": gen_info["full_prompt"],
        "model_id": gen_info["model_id"],
        "model_key": gen_info.get("model_key", req.model_key),
        "device": gen_info["device"],
        "generation_ms": gen_info["generation_ms"],
        "width": vec["width"],
        "height": vec["height"],
        "raw_image_b64": encode_rgb_png_base64(gen_info["raw_rgb"]),
        "cleaned_image_b64": encode_rgb_png_base64(gen_info["cleaned_rgb"]),
        "strokes": vec["strokes"],
        "construction_guides": vec["construction_guides"],
        "rough_strokes": vec["rough_strokes"],
        "solid_fills": vec["solid_fills"],
        "flatting_regions": vec["flatting_regions"],
        "svg_envelope": vec["svg_envelope"],
        "svg_centerline": vec["svg_centerline"],
        "svg_layered": vec["svg_layered"],
        "metrics": vec["metrics"],
    }


@app.post("/api/export_svg")
def export_edited_svg(req: ExportSVGRequest) -> Response:
    """Re-export user-edited strokes as Envelope, Centerline, or 4-Layer Process SVG."""
    svg_xml = export_dual_svg(
        req.strokes,
        req.solid_fills,
        width=req.width,
        height=req.height,
        mode=req.mode,
        construction_guides=req.construction_guides,
        rough_strokes=req.rough_strokes,
    )
    return Response(content=svg_xml, media_type="image/svg+xml")


@app.post("/api/export_video")
def export_process_video(req: ExportVideoRequest) -> Response:
    """Render and return an HD MP4 (H.264) or WebM (VP9) process timelapse video."""
    fmt = "webm" if req.video_format.lower() == "webm" else "mp4"
    try:
        video_bytes, mime = render_process_video_bytes(
            strokes=req.strokes,
            construction_guides=req.construction_guides,
            rough_strokes=req.rough_strokes,
            solid_fills=req.solid_fills,
            video_format=fmt,
            size=req.size,
            fps=req.fps,
            duration_sec=req.duration_sec,
            keep_draft=req.keep_draft,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video export failed: {exc}") from exc

    return Response(
        content=video_bytes,
        media_type=mime,
        headers={"Content-Disposition": f'attachment; filename="vectorline_process.{fmt}"'},
    )


@app.post("/api/evolution/step")
def evolution_step(req: EvolutionStepRequest) -> dict[str, Any]:
    """Run one causal round of Multi-Future Consensus + Darwinian Stroke Evolution."""
    try:
        return run_evolution_round(
            engine=engine,
            prompt=req.prompt,
            round_idx=req.round_idx,
            prev_strokes=req.prev_strokes,
            prev_solid_fills=req.prev_solid_fills,
            model_key=req.model_key,
            style=req.style,
            base_seed=req.seed,
            num_futures=req.num_futures,
            clean_mode=req.clean_mode,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evolution step failed: {exc}") from exc


@app.post("/api/evolution/run_all")
def evolution_run_all(req: EvolutionRunAllRequest) -> dict[str, Any]:
    """Run all 4 causal ESVE rounds sequentially starting from a completely blank canvas."""
    rounds: list[dict[str, Any]] = []
    cur_strokes: list[dict[str, Any]] = []
    cur_solids: list[list[list[float]]] = []
    try:
        for r_idx in (1, 2, 3, 4):
            snap = run_evolution_round(
                engine=engine,
                prompt=req.prompt,
                round_idx=r_idx,
                prev_strokes=cur_strokes,
                prev_solid_fills=cur_solids,
                model_key=req.model_key,
                style=req.style,
                base_seed=req.seed,
                num_futures=req.num_futures,
                clean_mode=req.clean_mode,
            )
            rounds.append(snap)
            cur_strokes = snap["active_strokes"]
            cur_solids = snap["solid_fills"]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evolution run_all failed: {exc}") from exc

    return {
        "prompt": req.prompt,
        "model_key": req.model_key,
        "num_futures": req.num_futures,
        "rounds": rounds,
    }


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the Web UI landing page."""
    return FileResponse(str(WEB_DIR / "index.html"))


def main() -> None:
    """Start Uvicorn development server."""
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765)


if __name__ == "__main__":
    main()
