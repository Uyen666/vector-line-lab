const SVG_NS = "http://www.w3.org/2000/svg";

const state = {
  data: null,
  mode: "playback", // playback | envelope | centerline | flatting | compare
  selectedStrokeIdx: null,
  dragInfo: null,
  flatColors: {},
  activeBucketColor: "#90dbf4",
  autoFlat: true,
  // 4-Stage Progressive Playback state (progress in [0, 1])
  pbProgress: 1.0,
  pbPlaying: false,
  pbSpeed: 1.0,
  pbKeepDraft: false,
  pbRafId: null,
  pbLastTs: 0,
  compareOpacity: 0.42,
  labLoaded: false,
};

// Stage progress boundaries:
// [0.00, 0.14] Stage 1: Construction Guides (blue dashed geometry)
// [0.14, 0.34] Stage 2: Rough Pencil Draft (gray simplified curves)
// [0.34, 0.93] Stage 3: Variable-Width Progressive Ink (T1 -> T2 -> T3 with moving pen nib)
// [0.93, 1.00] Stage 4: Draft Fade-out & Solid Black Fills
const STAGE_BOUNDS = { s1End: 0.14, s2End: 0.34, s3End: 0.93 };

const TIER_COLORS = { 1: "#2563eb", 2: "#10b981", 3: "#f59e0b" };

function el(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  return node;
}

// --- Geometry helpers ---
function sampleCubic(p0, p1, p2, p3, n = 16) {
  const pts = [];
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1);
    const omt = 1 - t;
    const x = omt**3 * p0[0] + 3 * omt**2 * t * p1[0] + 3 * omt * t**2 * p2[0] + t**3 * p3[0];
    const y = omt**3 * p0[1] + 3 * omt**2 * t * p1[1] + 3 * omt * t**2 * p2[1] + t**3 * p3[1];
    pts.push([x, y]);
  }
  return pts;
}

function sampleWidth(w, n = 16) {
  const out = [];
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1);
    const omt = 1 - t;
    out.push(omt**3 * w[0] + 3 * omt**2 * t * w[1] + 3 * omt * t**2 * w[2] + t**3 * w[3]);
  }
  return out;
}

function computeCenterlineD(stroke, W, H, fraction = 1.0) {
  const segs = stroke.segments;
  if (!segs || !segs.length) return { d: "", tip: null };
  if (fraction >= 0.999) {
    let d = `M ${(segs[0].p0[0] * W).toFixed(2)},${(segs[0].p0[1] * H).toFixed(2)}`;
    for (const s of segs) {
      d += ` C ${(s.p1[0] * W).toFixed(2)},${(s.p1[1] * H).toFixed(2)} ${(s.p2[0] * W).toFixed(2)},${(s.p2[1] * H).toFixed(2)} ${(s.p3[0] * W).toFixed(2)},${(s.p3[1] * H).toFixed(2)}`;
    }
    if (stroke.is_closed) d += " Z";
    const last = segs[segs.length - 1].p3;
    return { d, tip: [last[0] * W, last[1] * H] };
  }
  // Partial polyline sampling for smooth progressive drawing
  const spine = [];
  segs.forEach((seg, sIdx) => {
    const pts = sampleCubic(
      [seg.p0[0] * W, seg.p0[1] * H],
      [seg.p1[0] * W, seg.p1[1] * H],
      [seg.p2[0] * W, seg.p2[1] * H],
      [seg.p3[0] * W, seg.p3[1] * H],
      12
    );
    const start = sIdx > 0 ? 1 : 0;
    for (let i = start; i < pts.length; i++) spine.push(pts[i]);
  });
  const count = Math.max(2, Math.min(spine.length, Math.ceil(spine.length * fraction)));
  let d = `M ${spine[0][0].toFixed(2)},${spine[0][1].toFixed(2)}`;
  for (let i = 1; i < count; i++) d += ` L ${spine[i][0].toFixed(2)},${spine[i][1].toFixed(2)}`;
  return { d, tip: spine[count - 1] };
}

function computeEnvelopeD(stroke, W, H, fraction = 1.0) {
  const diag = Math.max(W, H);
  const spine = [];
  const radii = [];
  stroke.segments.forEach((seg, sIdx) => {
    const pts = sampleCubic(
      [seg.p0[0] * W, seg.p0[1] * H],
      [seg.p1[0] * W, seg.p1[1] * H],
      [seg.p2[0] * W, seg.p2[1] * H],
      [seg.p3[0] * W, seg.p3[1] * H],
      14
    );
    const r = sampleWidth(seg.widths, 14).map((v) => v * diag);
    const start = sIdx > 0 ? 1 : 0;
    for (let i = start; i < pts.length; i++) {
      spine.push(pts[i]);
      radii.push(r[i]);
    }
  });
  if (spine.length < 2) return { d: "", tip: null };
  const limit = fraction >= 0.999 ? spine.length : Math.max(2, Math.min(spine.length, Math.ceil(spine.length * fraction)));
  const left = [];
  const right = [];
  for (let i = 0; i < limit; i++) {
    const prev = spine[Math.max(0, i - 1)];
    const next = spine[Math.min(limit - 1, i + 1)];
    let tx = next[0] - prev[0];
    let ty = next[1] - prev[1];
    const len = Math.hypot(tx, ty) || 1e-6;
    tx /= len; ty /= len;
    const nx = -ty, ny = tx;
    const rad = radii[i];
    left.push([spine[i][0] + nx * rad, spine[i][1] + ny * rad]);
    right.push([spine[i][0] - nx * rad, spine[i][1] - ny * rad]);
  }
  const outline = left.concat(right.reverse());
  let d = `M ${outline[0][0].toFixed(2)},${outline[0][1].toFixed(2)}`;
  for (let i = 1; i < outline.length; i++) d += ` L ${outline[i][0].toFixed(2)},${outline[i][1].toFixed(2)}`;
  return { d: d + " Z", tip: spine[limit - 1] };
}

function drawGuideElement(g, W, H, opacity) {
  const base = { fill: "none", stroke: "#3b82f6", "stroke-opacity": opacity, "stroke-width": 1.15, "stroke-dasharray": "5 4" };
  if (g.kind === "rect") {
    return el("rect", { ...base, x: (g.x * W).toFixed(2), y: (g.y * H).toFixed(2), width: (g.w * W).toFixed(2), height: (g.h * H).toFixed(2) });
  }
  if (g.kind === "line") {
    return el("line", { ...base, x1: (g.x1 * W).toFixed(2), y1: (g.y1 * H).toFixed(2), x2: (g.x2 * W).toFixed(2), y2: (g.y2 * H).toFixed(2) });
  }
  if (g.kind === "ellipse") {
    const cx = g.cx * W, cy = g.cy * H;
    return el("ellipse", {
      ...base,
      cx: cx.toFixed(2), cy: cy.toFixed(2), rx: (g.rx * W).toFixed(2), ry: (g.ry * H).toFixed(2),
      transform: `rotate(${g.angle} ${cx.toFixed(2)} ${cy.toFixed(2)})`,
    });
  }
  return null;
}

function drawPenCursor(gPen, tip, color, labelText) {
  if (!tip) return;
  gPen.appendChild(el("circle", { cx: tip[0], cy: tip[1], r: 8.5, fill: color, "fill-opacity": 0.2 }));
  gPen.appendChild(el("circle", { cx: tip[0], cy: tip[1], r: 3.6, fill: color, stroke: "#fff", "stroke-width": 1.4 }));
  if (labelText) {
    const tx = Math.min(430, tip[0] + 10);
    const ty = Math.max(18, tip[1] - 8);
    const t = el("text", { x: tx, y: ty, fill: color, "font-size": 10, "font-weight": 700, "font-family": "sans-serif" });
    t.textContent = labelText;
    gPen.appendChild(t);
  }
}

// --- Canvas Rendering ---
function renderCanvas() {
  const svg = document.getElementById("vectorCanvas");
  const gRaster = document.getElementById("layer-raster");
  const gFlat = document.getElementById("layer-flatting");
  const gGuides = document.getElementById("layer-guides");
  const gRough = document.getElementById("layer-rough");
  const gSolid = document.getElementById("layer-solid");
  const gStrokes = document.getElementById("layer-strokes");
  const gPen = document.getElementById("layer-pen");
  const gHandles = document.getElementById("layer-handles");

  gRaster.innerHTML = "";
  gFlat.innerHTML = "";
  gGuides.innerHTML = "";
  gRough.innerHTML = "";
  gSolid.innerHTML = "";
  gStrokes.innerHTML = "";
  gPen.innerHTML = "";
  gHandles.innerHTML = "";

  if (!state.data) return;
  const { width: W, height: H, strokes, solid_fills, flatting_regions } = state.data;
  const guides = state.data.construction_guides || [];
  const roughs = state.data.rough_strokes || [];
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

  // === MODE: 4-Stage Progressive Vector Drawing Process ===
  if (state.mode === "playback") {
    const p = state.pbProgress;
    const { s1End, s2End, s3End } = STAGE_BOUNDS;

    // Auto fade-out of blue guides & gray rough draft during second half of inking (unless pbKeepDraft)
    let draftFade = 1.0;
    if (!state.pbKeepDraft && p > 0.62) {
      draftFade = Math.max(0.0, 1.0 - (p - 0.62) / (1.0 - 0.62));
    }

    let penTip = null;
    let penColor = "#ef4444";
    let penTag = "";

    // Stage 1: Construction Guides
    if (guides.length > 0 && draftFade > 0.01) {
      const s1Frac = Math.min(1.0, p / s1End);
      const visibleGuides = Math.ceil(guides.length * s1Frac);
      for (let i = 0; i < visibleGuides; i++) {
        const g = guides[i];
        const node = drawGuideElement(g, W, H, (0.34 * draftFade).toFixed(3));
        if (node) gGuides.appendChild(node);
        if (p < s1End && i === visibleGuides - 1) {
          penColor = "#2563eb";
          penTag = g.label || "構圖輔助";
          if (g.kind === "line") penTip = [g.x2 * W, g.y2 * H];
          else if (g.kind === "ellipse") penTip = [(g.cx + g.rx) * W, g.cy * H];
          else if (g.kind === "rect") penTip = [(g.x + g.w) * W, (g.y + g.h) * H];
        }
      }
    }

    // Stage 2: Rough Pencil Draft
    if (p >= s1End && roughs.length > 0 && draftFade > 0.01) {
      const s2Frac = Math.min(1.0, (p - s1End) / (s2End - s1End));
      const exactIdx = s2Frac * roughs.length;
      const fullCount = Math.floor(exactIdx);
      const partialFrac = exactIdx - fullCount;
      for (let i = 0; i < Math.min(fullCount, roughs.length); i++) {
        const res = computeCenterlineD(roughs[i], W, H, 1.0);
        gRough.appendChild(el("path", {
          d: res.d, fill: "none", stroke: "#64748b",
          "stroke-opacity": (0.44 * draftFade).toFixed(3),
          "stroke-width": 1.4, "stroke-linecap": "round",
        }));
      }
      if (p < s2End && fullCount < roughs.length && partialFrac > 0.02) {
        const res = computeCenterlineD(roughs[fullCount], W, H, partialFrac);
        gRough.appendChild(el("path", {
          d: res.d, fill: "none", stroke: "#475569",
          "stroke-opacity": (0.62 * draftFade).toFixed(3),
          "stroke-width": 1.6, "stroke-linecap": "round",
        }));
        penTip = res.tip;
        penColor = "#64748b";
        penTag = "粗略草稿";
      }
    }

    // Stage 3: Variable-Width Progressive Ink (T1 -> T2 -> T3)
    if (p >= s2End && strokes.length > 0) {
      const s3Frac = Math.min(1.0, (p - s2End) / (s3End - s2End));
      const exactIdx = s3Frac * strokes.length;
      const fullCount = Math.floor(exactIdx);
      const partialFrac = exactIdx - fullCount;

      for (let i = 0; i < Math.min(fullCount, strokes.length); i++) {
        const s = strokes[i];
        const isSel = i === state.selectedStrokeIdx;
        const env = computeEnvelopeD(s, W, H, 1.0);
        const path = el("path", { d: env.d, fill: isSel ? "#2563eb" : "#111111", class: "stroke-selectable" });
        path.addEventListener("click", (e) => {
          e.stopPropagation();
          state.selectedStrokeIdx = i;
          updateInspector();
          renderCanvas();
        });
        gStrokes.appendChild(path);
      }

      if (p < s3End && fullCount < strokes.length && partialFrac > 0.01) {
        const curStroke = strokes[fullCount];
        const env = computeEnvelopeD(curStroke, W, H, partialFrac);
        gStrokes.appendChild(el("path", { d: env.d, fill: "#111111" }));
        penTip = env.tip;
        penColor = "#ef4444";
        penTag = `清線 T${curStroke.tier}`;
      }
    }

    // Stage 4: Solid Ink Fills fade in cleanly
    if (p >= s3End && solid_fills.length > 0) {
      const s4Frac = Math.min(1.0, (p - s3End) / (1.0 - s3End));
      solid_fills.forEach((poly) => {
        const pts = poly.map((pt) => `${(pt[0] * W).toFixed(1)},${(pt[1] * H).toFixed(1)}`).join(" ");
        gSolid.appendChild(el("polygon", { points: pts, fill: "#111111", "fill-opacity": s4Frac.toFixed(3) }));
      });
    }

    if (p < 0.995) drawPenCursor(gPen, penTip, penColor, penTag);
    updatePlaybackUI();
    return;
  }

  // === OTHER MODES (envelope / centerline / flatting / compare) ===
  if (state.mode === "compare") {
    gRaster.appendChild(el("image", { href: state.data.cleaned_image_b64, x: 0, y: 0, width: W, height: H, opacity: state.compareOpacity }));
  }

  if (state.mode === "flatting") {
    flatting_regions.forEach((reg) => {
      const fill = state.flatColors[reg.id] ?? (state.autoFlat ? reg.default_color : "transparent");
      const path = el("path", {
        d: reg.d, fill, "fill-opacity": fill === "transparent" ? 0 : 0.85,
        stroke: "rgba(108,140,255,0.25)", "stroke-width": 0.6, style: "cursor:pointer",
      });
      path.addEventListener("click", () => {
        state.flatColors[reg.id] = state.activeBucketColor;
        renderCanvas();
      });
      gFlat.appendChild(path);
    });
  }

  solid_fills.forEach((poly) => {
    const pts = poly.map((p) => `${(p[0] * W).toFixed(1)},${(p[1] * H).toFixed(1)}`).join(" ");
    gSolid.appendChild(el("polygon", {
      points: pts,
      fill: state.mode === "centerline" ? "rgba(17,17,17,0.25)" : "#111111",
      stroke: state.mode === "centerline" ? "#7c3aed" : "none",
      "stroke-width": state.mode === "centerline" ? 1 : 0,
    }));
  });

  for (let i = 0; i < strokes.length; i++) {
    const s = strokes[i];
    const isSel = i === state.selectedStrokeIdx;
    if (state.mode === "centerline") {
      const path = el("path", {
        d: computeCenterlineD(s, W, H, 1.0).d,
        fill: "none",
        stroke: isSel ? "#ef4444" : TIER_COLORS[s.tier] || "#2563eb",
        "stroke-width": isSel ? 2.6 : 1.7,
        "stroke-linecap": "round",
        class: "stroke-selectable",
      });
      path.addEventListener("click", (e) => {
        e.stopPropagation();
        state.selectedStrokeIdx = i;
        updateInspector();
        renderCanvas();
      });
      gStrokes.appendChild(path);
    } else if (state.mode === "compare") {
      gStrokes.appendChild(el("path", { d: computeEnvelopeD(s, W, H, 1.0).d, fill: "#e11d48", "fill-opacity": 0.72 }));
    } else {
      const path = el("path", { d: computeEnvelopeD(s, W, H, 1.0).d, fill: isSel ? "#2563eb" : "#111111", class: "stroke-selectable" });
      path.addEventListener("click", (e) => {
        e.stopPropagation();
        state.selectedStrokeIdx = i;
        updateInspector();
        renderCanvas();
      });
      gStrokes.appendChild(path);
    }
  }

  // Draggable cubic Bezier control handles in centerline mode
  if (state.mode === "centerline" && state.selectedStrokeIdx !== null && strokes[state.selectedStrokeIdx]) {
    const s = strokes[state.selectedStrokeIdx];
    s.segments.forEach((seg, segIdx) => {
      const p0 = [seg.p0[0] * W, seg.p0[1] * H];
      const p1 = [seg.p1[0] * W, seg.p1[1] * H];
      const p2 = [seg.p2[0] * W, seg.p2[1] * H];
      const p3 = [seg.p3[0] * W, seg.p3[1] * H];

      gHandles.appendChild(el("line", { x1: p0[0], y1: p0[1], x2: p1[0], y2: p1[1], stroke: "#94a3b8", "stroke-width": 1, "stroke-dasharray": "3 2" }));
      gHandles.appendChild(el("line", { x1: p3[0], y1: p3[1], x2: p2[0], y2: p2[1], stroke: "#94a3b8", "stroke-width": 1, "stroke-dasharray": "3 2" }));

      [["p0", p0, "#ef4444", 4.8], ["p1", p1, "#3b82f6", 4.0], ["p2", p2, "#3b82f6", 4.0], ["p3", p3, "#ef4444", 4.8]].forEach(([key, pt, color, rad]) => {
        const c = el("circle", { cx: pt[0], cy: pt[1], r: rad, fill: color, stroke: "#fff", "stroke-width": 1.3, class: "handle-pt" });
        c.addEventListener("pointerdown", (ev) => {
          ev.stopPropagation();
          state.dragInfo = { strokeIdx: state.selectedStrokeIdx, segIdx, key };
        });
        gHandles.appendChild(c);
      });
    });
  }
}

function updateInspector() {
  const box = document.getElementById("strokeInspector");
  if (!state.data || state.selectedStrokeIdx === null || !state.data.strokes[state.selectedStrokeIdx]) {
    box.textContent = "尚未選取筆畫（請點擊畫布上任一線條）";
    return;
  }
  const s = state.data.strokes[state.selectedStrokeIdx];
  const seg0 = s.segments[0];
  const fmt = (p) => `(${p[0].toFixed(3)}, ${p[1].toFixed(3)})`;
  const fw = (w) => w.map((x) => (x * state.data.width).toFixed(2) + "px").join(", ");
  box.textContent =
    `Stroke ID : ${s.id}  |  Tier ${s.tier}  |  Closed: ${s.is_closed}\n` +
    `Arc Length: ${s.arc_length_px} px  |  Cubic Segments: ${s.segments.length}\n\n` +
    `[Segment 0 — 三次貝茲 B(t)]\n` +
    `  P0 = ${fmt(seg0.p0)}\n` +
    `  P1 = ${fmt(seg0.p1)}\n` +
    `  P2 = ${fmt(seg0.p2)}\n` +
    `  P3 = ${fmt(seg0.p3)}\n\n` +
    `[筆壓寬度曲線 W(t)]\n` +
    `  w0..w3 = [${fw(seg0.widths)}]`;
}

// --- 60 FPS Progressive Playback Controller ---
function getStageIndex(p) {
  if (p < STAGE_BOUNDS.s1End) return 1;
  if (p < STAGE_BOUNDS.s2End) return 2;
  if (p < STAGE_BOUNDS.s3End) return 3;
  return 4;
}

function updatePlaybackUI() {
  const scrubber = document.getElementById("pbScrubber");
  const statusEl = document.getElementById("pbStatus");
  const playBtn = document.getElementById("pbPlayBtn");
  if (!scrubber || !statusEl || !state.data) return;

  scrubber.value = Math.round(state.pbProgress * 1000);
  if (playBtn) playBtn.textContent = state.pbPlaying ? "⏸ 暫停" : "▶ 播放";

  const stg = getStageIndex(state.pbProgress);
  document.querySelectorAll(".stage-pill").forEach((pill) => {
    pill.classList.toggle("active-stage", Number(pill.dataset.stage) === stg);
  });

  const totalStrokes = state.data.strokes.length;
  if (stg === 1) {
    statusEl.textContent = `Stage 1/4 構圖輔助線（${(state.data.construction_guides || []).length} 組幾何）`;
  } else if (stg === 2) {
    statusEl.textContent = `Stage 2/4 粗略鉛筆草稿（${(state.data.rough_strokes || []).length} 筆）`;
  } else if (stg === 3) {
    const frac = (state.pbProgress - STAGE_BOUNDS.s2End) / (STAGE_BOUNDS.s3End - STAGE_BOUNDS.s2End);
    const cur = Math.min(totalStrokes, Math.max(1, Math.ceil(frac * totalStrokes)));
    statusEl.textContent = `Stage 3/4 變寬正式清線 · ${cur} / ${totalStrokes} 筆`;
  } else {
    statusEl.textContent = `Stage 4/4 草稿淡出 & 完稿（${totalStrokes} 筆 + ${state.data.solid_fills.length} 實心塊）`;
  }
}

function stopPlayback() {
  state.pbPlaying = false;
  if (state.pbRafId !== null) {
    cancelAnimationFrame(state.pbRafId);
    state.pbRafId = null;
  }
  const playBtn = document.getElementById("pbPlayBtn");
  if (playBtn) playBtn.textContent = "▶ 播放";
}

function startPlayback(fromStart = false) {
  stopPlayback();
  if (!state.data) return;
  if (fromStart || state.pbProgress >= 0.999) state.pbProgress = 0.0;
  state.pbPlaying = true;
  state.pbLastTs = performance.now();

  // Base duration ~10 seconds at 1x speed (scales gently with stroke count)
  const totalDurMs = Math.max(6500, Math.min(14000, 5000 + state.data.strokes.length * 24));

  function tick(now) {
    if (!state.pbPlaying) return;
    const dt = Math.min(64, now - state.pbLastTs);
    state.pbLastTs = now;
    state.pbProgress = Math.min(1.0, state.pbProgress + (dt * state.pbSpeed) / totalDurMs);
    renderCanvas();
    if (state.pbProgress >= 1.0) {
      stopPlayback();
      return;
    }
    state.pbRafId = requestAnimationFrame(tick);
  }
  state.pbRafId = requestAnimationFrame(tick);
}

function renderSubToolbar() {
  const bar = document.getElementById("subToolbar");
  stopPlayback();
  bar.innerHTML = "";
  if (!state.data) {
    bar.classList.add("hidden");
    return;
  }

  if (state.mode === "playback") {
    bar.classList.remove("hidden");
    const row1 = document.createElement("div");
    row1.className = "pb-row";

    const playBtn = document.createElement("button");
    playBtn.id = "pbPlayBtn";
    playBtn.className = "chip";
    playBtn.textContent = "▶ 播放";
    playBtn.onclick = () => (state.pbPlaying ? stopPlayback() : startPlayback(false));

    const replayBtn = document.createElement("button");
    replayBtn.className = "chip";
    replayBtn.textContent = "↺ 從頭繪製";
    replayBtn.onclick = () => startPlayback(true);

    const speedSel = document.createElement("select");
    speedSel.style.cssText = "width:auto;padding:3px 8px;font-size:11px;";
    [[0.5, "0.5× 慢速觀察"], [1, "1× 標準"], [2, "2× 快速"], [4, "4× 縮時"]].forEach(([v, lbl]) => {
      const o = document.createElement("option");
      o.value = v; o.textContent = lbl;
      if (v === state.pbSpeed) o.selected = true;
      speedSel.appendChild(o);
    });
    speedSel.onchange = () => { state.pbSpeed = Number(speedSel.value); };

    const keepWrap = document.createElement("label");
    keepWrap.style.cssText = "display:flex;align-items:center;gap:4px;font-size:11px;color:#93a1be;cursor:pointer;";
    const keepChk = document.createElement("input");
    keepChk.type = "checkbox";
    keepChk.checked = state.pbKeepDraft;
    keepChk.onchange = () => { state.pbKeepDraft = keepChk.checked; renderCanvas(); };
    keepWrap.append(keepChk, "保留草稿層");

    const statusEl = document.createElement("span");
    statusEl.id = "pbStatus";
    statusEl.className = "pb-status";

    row1.append(playBtn, replayBtn, speedSel, keepWrap, statusEl);

    const row2 = document.createElement("div");
    row2.className = "pb-row";

    const pills = document.createElement("div");
    pills.className = "stage-pills";
    [
      [1, "1. 構圖輔助線", 0.135],
      [2, "2. 粗略草稿", 0.335],
      [3, "3. 變寬清線", 0.68],
      [4, "4. 淡出完稿", 1.0],
    ].forEach(([stg, text, jumpP]) => {
      const b = document.createElement("button");
      b.className = "stage-pill";
      b.dataset.stage = stg;
      b.textContent = text;
      b.onclick = () => {
        stopPlayback();
        state.pbProgress = jumpP;
        renderCanvas();
      };
      pills.appendChild(b);
    });

    const scrubber = document.createElement("input");
    scrubber.id = "pbScrubber";
    scrubber.type = "range";
    scrubber.min = 0;
    scrubber.max = 1000;
    scrubber.value = Math.round(state.pbProgress * 1000);
    scrubber.style.flex = "1";
    scrubber.oninput = () => {
      stopPlayback();
      state.pbProgress = Number(scrubber.value) / 1000;
      renderCanvas();
    };

    row2.append(pills, scrubber);
    bar.append(row1, row2);
    updatePlaybackUI();
  } else if (state.mode === "flatting") {
    bar.classList.remove("hidden");
    const colors = ["#90dbf4", "#ffcfd2", "#cfbaf0", "#d8f3dc", "#fbf8cc", "#ffd6a5", "#ffffff"];
    bar.innerHTML = `<span>偵測到 <strong>${state.data.flatting_regions.length}</strong> 個閉合可填色區域｜選色後點擊區域：</span>`;
    colors.forEach((c) => {
      const btn = document.createElement("button");
      btn.style.cssText = `width:22px;height:22px;border-radius:50%;border:2px solid ${c === state.activeBucketColor ? "#fff" : "#334"};background:${c};cursor:pointer;`;
      btn.onclick = () => { state.activeBucketColor = c; renderSubToolbar(); };
      bar.appendChild(btn);
    });
    const toggle = document.createElement("button");
    toggle.className = "chip";
    toggle.textContent = state.autoFlat ? "清除自動平塗" : "一鍵自動平塗";
    toggle.onclick = () => {
      state.autoFlat = !state.autoFlat;
      if (!state.autoFlat) state.flatColors = {};
      renderSubToolbar();
      renderCanvas();
    };
    bar.appendChild(toggle);
  } else if (state.mode === "compare") {
    bar.classList.remove("hidden");
    bar.innerHTML = `<span>底圖透明度：</span>`;
    const r = document.createElement("input");
    r.type = "range"; r.min = 0; r.max = 1; r.step = 0.05; r.value = state.compareOpacity;
    r.style.width = "160px";
    r.oninput = () => { state.compareOpacity = Number(r.value); renderCanvas(); };
    bar.appendChild(r);
    const note = document.createElement("span");
    note.textContent = "（紅色為向量重建結果，灰黑為原始抽線底圖）";
    bar.appendChild(note);
  } else {
    bar.classList.add("hidden");
  }
}

// --- Pointer Dragging on SVG Control Points ---
const svgEl = document.getElementById("vectorCanvas");
svgEl.addEventListener("pointermove", (ev) => {
  if (!state.dragInfo || !state.data) return;
  const rect = svgEl.getBoundingClientRect();
  const nx = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
  const { strokeIdx, segIdx, key } = state.dragInfo;
  const segs = state.data.strokes[strokeIdx].segments;
  segs[segIdx][key] = [Number(nx.toFixed(5)), Number(ny.toFixed(5))];
  if (key === "p3" && segIdx + 1 < segs.length) segs[segIdx + 1].p0 = [...segs[segIdx].p3];
  if (key === "p0" && segIdx - 1 >= 0) segs[segIdx - 1].p3 = [...segs[segIdx].p0];
  updateInspector();
  renderCanvas();
});

window.addEventListener("pointerup", () => { state.dragInfo = null; });

// --- API Actions ---
async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const info = await res.json();
    const badge = document.getElementById("gpuStatus");
    const ffTag = info.ffmpeg_available ? " · FFmpeg 就緒" : "";
    badge.textContent = info.cuda_available
      ? `GPU 就緒：${info.gpu_name}${ffTag}`
      : `CPU 模式${ffTag}`;
  } catch {
    document.getElementById("gpuStatus").textContent = "API 連線異常";
  }
}

async function runGeneration(useBenchmark = false) {
  stopPlayback();
  const overlay = document.getElementById("loadingOverlay");
  const loadText = document.getElementById("loadingText");
  const modelKey = document.getElementById("modelSelect").value;
  overlay.classList.remove("hidden");
  loadText.textContent = useBenchmark
    ? "正在建構 4 階段向量繪製過程（輔助線 → 草稿 → 變寬清線）..."
    : `正在於本地 GPU 執行 ${modelKey} 文字生圖 + 4 階段拓撲向量化（首次切換模型會載入權重）...`;

  const payload = {
    prompt: document.getElementById("promptInput").value.trim() || "cute anime catgirl portrait",
    model_key: modelKey,
    style: document.getElementById("styleSelect").value,
    seed: Number(document.getElementById("seedInput").value) || 42,
    steps: Number(document.getElementById("stepsInput").value) || 18,
    clean_mode: document.getElementById("cleanModeSelect").value,
    gap_close_radius_px: Number(document.getElementById("gapSlider").value),
    fit_tolerance_px: Number(document.getElementById("tolSlider").value),
    max_stroke_radius_px: Number(document.getElementById("solidSlider").value),
    use_benchmark: useBenchmark,
  };

  try {
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Generation failed");
    }
    const data = await res.json();
    state.data = data;
    state.selectedStrokeIdx = data.strokes.length > 0 ? 0 : null;
    state.flatColors = {};

    const m = data.metrics;
    document.getElementById("mStrokes").textContent = m.stroke_count;
    document.getElementById("mSegments").textContent = m.bezier_segment_count;
    document.getElementById("mClosure").textContent = `${(m.endpoint_closure_rate * 100).toFixed(1)}%`;
    document.getElementById("mFrag").textContent = `${(m.fragmentation_ratio * 100).toFixed(1)}%`;
    document.getElementById("mSpearman").textContent = m.coarse_to_fine_spearman.toFixed(3);
    document.getElementById("mChamfer").textContent = `${m.chamfer_distance_px} px`;
    document.getElementById("mIou").textContent = `${(m.ink_iou * 100).toFixed(1)}%`;
    document.getElementById("mLatency").textContent = `${Math.round(data.generation_ms)} / ${Math.round(m.latency_ms)} ms`;

    document.getElementById("rawThumb").src = data.raw_image_b64;
    document.getElementById("cleanThumb").src = data.cleaned_image_b64;
    const meta = document.getElementById("promptMeta");
    meta.classList.remove("hidden");
    meta.textContent = `模型：${data.model_id} (${data.device})｜輔助線 ${(data.construction_guides || []).length} 組 · 草稿 ${(data.rough_strokes || []).length} 筆`;

    document.getElementById("exportMp4Btn").disabled = false;
    document.getElementById("exportWebmBtn").disabled = false;
    document.getElementById("exportLayeredBtn").disabled = false;
    document.getElementById("exportEnvelopeBtn").disabled = false;
    document.getElementById("exportCenterlineBtn").disabled = false;

    renderSubToolbar();
    updateInspector();
    if (state.mode === "playback") {
      startPlayback(true);
    } else {
      renderCanvas();
    }
  } catch (err) {
    alert(`生成失敗：${err.message}`);
  } finally {
    overlay.classList.add("hidden");
  }
}

async function downloadVideo(format) {
  if (!state.data) return;
  const btn = document.getElementById(format === "webm" ? "exportWebmBtn" : "exportMp4Btn");
  const origText = btn.textContent;
  btn.disabled = true;
  btn.textContent = `正在轉檔 ${format.toUpperCase()} 影片...`;
  try {
    const res = await fetch("/api/export_video", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        strokes: state.data.strokes,
        construction_guides: state.data.construction_guides || [],
        rough_strokes: state.data.rough_strokes || [],
        solid_fills: state.data.solid_fills || [],
        video_format: format,
        size: Number(document.getElementById("videoResSelect").value) || 768,
        fps: 30,
        duration_sec: Number(document.getElementById("videoDurSelect").value) || 8,
        keep_draft: state.pbKeepDraft,
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Video export failed");
    }
    const blob = await res.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `vectorline_process.${format}`;
    a.click();
    URL.revokeObjectURL(a.href);
  } catch (err) {
    alert(`影片匯出失敗：${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = origText;
  }
}

async function downloadSvg(mode) {
  if (!state.data) return;
  const res = await fetch("/api/export_svg", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      strokes: state.data.strokes,
      solid_fills: state.data.solid_fills,
      construction_guides: state.data.construction_guides || [],
      rough_strokes: state.data.rough_strokes || [],
      width: state.data.width,
      height: state.data.height,
      mode,
    }),
  });
  const svgText = await res.text();
  const blob = new Blob([svgText], { type: "image/svg+xml" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `vectorline_${mode}.svg`;
  a.click();
  URL.revokeObjectURL(a.href);
}

// --- Scientific Lab View (H1, H2, H3) ---
async function loadExperiments(refresh = false) {
  const btn = document.getElementById("rerunExpBtn");
  btn.disabled = true;
  btn.textContent = "執行本機驗證中...";
  try {
    const res = await fetch(`/api/experiments?refresh=${refresh}`);
    const rep = await res.json();
    renderLabReport(rep);
    state.labLoaded = true;
  } finally {
    btn.disabled = false;
    btn.textContent = "重新執行本機實測";
  }
}

function renderLabReport(rep) {
  const h1 = rep.h1_differentiable_renderer;
  const h2 = rep.h2_topology_ablation;
  document.getElementById("h1Badge").textContent = rep.summary.h1_verified ? "實測驗證成立 ✓" : "待觀察";
  document.getElementById("h2Badge").textContent =
    `筆畫精簡 ${rep.summary.h2_stroke_reduction_pct}% · 閉合面 ${rep.summary.h3_flatting_regions_proposed} 區`;

  const curveSvg = document.getElementById("h1CurveSvg");
  curveSvg.innerHTML = "";
  const W = 260, H = 220;
  const drawCubic = (pts, color, dash = "", sw = 3) => {
    const d = `M ${pts[0][0]*W},${pts[0][1]*H} C ${pts[1][0]*W},${pts[1][1]*H} ${pts[2][0]*W},${pts[2][1]*H} ${pts[3][0]*W},${pts[3][1]*H}`;
    curveSvg.appendChild(el("path", { d, fill: "none", stroke: color, "stroke-width": sw, "stroke-dasharray": dash, "stroke-linecap": "round" }));
  };
  drawCubic(h1.init_pts, "#94a3b8", "4 4", 2);
  drawCubic(h1.gt_pts, "#111827", "", 5.5);
  drawCubic(h1.turn4_original.final_pts, "#ef4444", "", 2.5);
  drawCubic(h1.proposed_fix.final_pts, "#10b981", "", 3);

  const lossSvg = document.getElementById("h1LossSvg");
  lossSvg.innerHTML = "";
  const lw = 320, lh = 220, pad = 28;
  const ha = h1.turn4_original.loss_history;
  const hb = h1.proposed_fix.loss_history;
  const maxL = Math.max(...ha, ...hb, 0.01);
  const toPoly = (arr) =>
    arr.map((v, i) => `${pad + (i / Math.max(arr.length - 1, 1)) * (lw - 2*pad)},${lh - pad - (v / maxL) * (lh - 2*pad)}`).join(" ");
  lossSvg.appendChild(el("line", { x1: pad, y1: lh - pad, x2: lw - pad, y2: lh - pad, stroke: "#cbd5e1" }));
  lossSvg.appendChild(el("line", { x1: pad, y1: pad, x2: pad, y2: lh - pad, stroke: "#cbd5e1" }));
  lossSvg.appendChild(el("polyline", { points: toPoly(ha), fill: "none", stroke: "#ef4444", "stroke-width": 2.4 }));
  lossSvg.appendChild(el("polyline", { points: toPoly(hb), fill: "none", stroke: "#10b981", "stroke-width": 2.6 }));

  document.getElementById("h1Table").innerHTML = `
    <thead><tr><th>方法（裝置：${h1.device}）</th><th>最終 IoU</th><th>最終 Sharp MSE</th><th>寬度 MAE</th><th>還原寬度 [w0..w3]（目標 ${h1.gt_widths.join(", ")}）</th><th>耗時</th></tr></thead>
    <tbody>
      <tr><td>${h1.turn4_original.name}</td><td>${(h1.turn4_original.final_iou*100).toFixed(1)}%</td><td>${h1.turn4_original.final_mse}</td><td>${h1.turn4_original.width_mae}</td><td>[${h1.turn4_original.final_widths.join(", ")}]</td><td>${h1.turn4_original.elapsed_ms} ms</td></tr>
      <tr class="highlight"><td>${h1.proposed_fix.name}</td><td>${(h1.proposed_fix.final_iou*100).toFixed(1)}%</td><td>${h1.proposed_fix.final_mse}</td><td>${h1.proposed_fix.width_mae}</td><td>[${h1.proposed_fix.final_widths.join(", ")}]</td><td>${h1.proposed_fix.elapsed_ms} ms</td></tr>
    </tbody>`;

  const rows = [h2.baseline_a_random_diff, h2.baseline_b_naive_skeleton, h2.proposed_c_topology_first];
  document.getElementById("h2Table").innerHTML = `
    <thead><tr><th>方法</th><th>有效筆畫數</th><th>碎線占比</th><th>端點閉合率</th><th>由粗到細 ρ</th><th>Chamfer (px)</th><th>筆畫 IoU</th><th>平塗閉合區</th><th>耗時</th></tr></thead>
    <tbody>
      ${rows.map((r, i) => `
        <tr class="${i === 2 ? "highlight" : ""}">
          <td>${r.name}</td>
          <td>${r.metrics.stroke_count}</td>
          <td>${(r.metrics.fragmentation_ratio * 100).toFixed(1)}%</td>
          <td>${(r.metrics.endpoint_closure_rate * 100).toFixed(1)}%</td>
          <td>${r.metrics.coarse_to_fine_spearman}</td>
          <td>${r.metrics.chamfer_distance_px}</td>
          <td>${(r.metrics.ink_iou * 100).toFixed(1)}%</td>
          <td>${r.flatting_regions_count}</td>
          <td>${r.metrics.latency_ms} ms</td>
        </tr>`).join("")}
    </tbody>`;

  document.getElementById("h2BenchImg").src = h2.benchmark_image_b64;
  document.getElementById("h2NaiveSvg").innerHTML = h2.baseline_b_naive_skeleton.svg_envelope;
  document.getElementById("h2ProposedSvg").innerHTML = h2.proposed_c_topology_first.svg_envelope;
}

// --- Wire Events ---
document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.view;
    document.getElementById("view-studio").classList.toggle("active-view", target === "studio");
    document.getElementById("view-esve").classList.toggle("active-view", target === "esve");
    document.getElementById("view-lab").classList.toggle("active-view", target === "lab");
    if (target === "lab" && !state.labLoaded) loadExperiments(false);
  });
});

// =========================================================================
// ESVE — Evolutionary Stochastic Vector Equilibrium (Multi-Future Trial & Error)
// =========================================================================
const esveState = {
  rounds: [], // array of round snapshots (index 0 = Round 1 .. index 3 = Round 4)
  viewIdx: -1, // currently inspected round index
  selectedStrokeIdx: null,
  dragInfo: null, // { strokeIdx, segIdx, key }
  showHeatmap: true,
  showErased: true,
  showGhost: true,
  editHandles: true,
};

function currentEsveSnap() {
  if (esveState.viewIdx < 0 || esveState.viewIdx >= esveState.rounds.length) return null;
  return esveState.rounds[esveState.viewIdx];
}

function renderEsveCanvas() {
  const gHeat = document.getElementById("esve-heatmap");
  const gErased = document.getElementById("esve-erased");
  const gGhost = document.getElementById("esve-ghost");
  const gSolid = document.getElementById("esve-solid");
  const gActive = document.getElementById("esve-active");
  const gHandles = document.getElementById("esve-handles");
  if (!gHeat) return;

  gHeat.innerHTML = "";
  gErased.innerHTML = "";
  gGhost.innerHTML = "";
  gSolid.innerHTML = "";
  gActive.innerHTML = "";
  gHandles.innerHTML = "";

  const snap = currentEsveSnap();
  if (!snap) return;

  const W = snap.width || 512;
  const H = snap.height || 512;
  document.getElementById("esveCanvas").setAttribute("viewBox", `0 0 ${W} ${H}`);

  // 1. Epistemic Uncertainty Heatmap underlay (subtle lavender aura in Rounds 1-3, clean in Round 4)
  if (esveState.showHeatmap && snap.uncertainty_heatmap_b64 && snap.round < 4) {
    gHeat.appendChild(el("image", {
      href: snap.uncertainty_heatmap_b64, x: 0, y: 0, width: W, height: H, opacity: 0.30,
    }));
  }

  // 2. Erased mistakes from this round (crisp 1.1px red correction pencil dashed line)
  if (esveState.showErased && snap.erased_strokes) {
    snap.erased_strokes.forEach((es) => {
      const res = computeCenterlineD(es, W, H, 1.0);
      if (res.d) {
        gErased.appendChild(el("path", {
          d: res.d, fill: "none", stroke: "#ef4444", "stroke-opacity": snap.round === 4 ? 0.35 : 0.62,
          "stroke-width": 1.15, "stroke-dasharray": "4 3", "stroke-linecap": "round",
        }));
      }
    });
  }

  // 3. Solid fills
  (snap.solid_fills || []).forEach((poly) => {
    const pts = poly.map((p) => `${(p[0] * W).toFixed(1)},${(p[1] * H).toFixed(1)}`).join(" ");
    gSolid.appendChild(el("polygon", { points: pts, fill: "#111111" }));
  });

  // 4. Active strokes (delicate exploratory pencil vs crisp jet-black anime ink)
  snap.active_strokes.forEach((s, idx) => {
    const isSel = idx === esveState.selectedStrokeIdx;
    if (s.status === "EXPLORE") {
      if (!esveState.showGhost) return;
      const res = computeCenterlineD(s, W, H, 1.0);
      const p = el("path", {
        d: res.d, fill: "none", stroke: isSel ? "#2563eb" : "#64748b",
        "stroke-opacity": isSel ? 0.9 : 0.42, "stroke-width": 1.05,
        "stroke-dasharray": "3 3", class: "stroke-selectable",
      });
      p.addEventListener("click", (e) => {
        e.stopPropagation();
        esveState.selectedStrokeIdx = idx;
        renderEsveCanvas();
      });
      gGhost.appendChild(p);
      return;
    }

    const env = computeEnvelopeD(s, W, H, 1.0);
    // Keep anime ink crisp jet-black; subtle emerald tint only on active mutated strokes in R2-R3
    let fill = "#111111";
    if (isSel) fill = "#2563eb";
    else if (s.status === "MUTATED" && snap.round < 4) fill = "#065f46";
    const p = el("path", { d: env.d, fill, class: "stroke-selectable" });
    p.addEventListener("click", (e) => {
      e.stopPropagation();
      esveState.selectedStrokeIdx = idx;
      renderEsveCanvas();
    });
    gActive.appendChild(p);
  });

  // 5. Draggable cubic Bezier handles for live mid-round causal intervention!
  if (esveState.editHandles && esveState.selectedStrokeIdx !== null && snap.active_strokes[esveState.selectedStrokeIdx]) {
    const s = snap.active_strokes[esveState.selectedStrokeIdx];
    s.segments.forEach((seg, segIdx) => {
      const p0 = [seg.p0[0] * W, seg.p0[1] * H];
      const p1 = [seg.p1[0] * W, seg.p1[1] * H];
      const p2 = [seg.p2[0] * W, seg.p2[1] * H];
      const p3 = [seg.p3[0] * W, seg.p3[1] * H];
      gHandles.appendChild(el("line", { x1: p0[0], y1: p0[1], x2: p1[0], y2: p1[1], stroke: "#94a3b8", "stroke-width": 1, "stroke-dasharray": "3 2" }));
      gHandles.appendChild(el("line", { x1: p3[0], y1: p3[1], x2: p2[0], y2: p2[1], stroke: "#94a3b8", "stroke-width": 1, "stroke-dasharray": "3 2" }));
      [["p0", p0, "#ef4444", 5.0], ["p1", p1, "#3b82f6", 4.2], ["p2", p2, "#3b82f6", 4.2], ["p3", p3, "#ef4444", 5.0]].forEach(([key, pt, color, rad]) => {
        const c = el("circle", { cx: pt[0], cy: pt[1], r: rad, fill: color, stroke: "#fff", "stroke-width": 1.3, class: "handle-pt" });
        c.addEventListener("pointerdown", (ev) => {
          ev.stopPropagation();
          esveState.dragInfo = { strokeIdx: esveState.selectedStrokeIdx, segIdx, key };
        });
        gHandles.appendChild(c);
      });
    });
  }
}

function renderEsvePanels() {
  const snap = currentEsveSnap();
  const stepBtn = document.getElementById("esveStepBtn");
  const nextR = Math.min(4, esveState.rounds.length + 1);
  if (esveState.rounds.length === 0) {
    stepBtn.textContent = "執行下一輪（Round 1 空白起稿）";
    stepBtn.disabled = false;
  } else if (esveState.rounds.length < 4) {
    stepBtn.textContent = `以目前畫布繼續演化（執行 Round ${nextR}）`;
    stepBtn.disabled = false;
  } else {
    stepBtn.textContent = "已完成 4 輪演化（可點任一輪改線或重置）";
    stepBtn.disabled = false;
  }

  document.querySelectorAll("#esveRoundBar .mode-btn").forEach((b) => {
    const r = Number(b.dataset.eround);
    b.disabled = r > esveState.rounds.length;
    b.classList.toggle("active", snap && snap.round === r);
  });

  if (!snap) {
    document.getElementById("eRound").textContent = "0 / 4";
    document.getElementById("eUnc").textContent = "—";
    document.getElementById("eErased").textContent = "—";
    document.getElementById("eMutated").textContent = "—";
    document.getElementById("eBorn").textContent = "—";
    document.getElementById("eExplore").textContent = "—";
    document.getElementById("esveActionLog").textContent = "空白畫布就緒：點擊左側按鈕啟動多未來分岔試錯。";
    document.getElementById("esveFuturesGrid").innerHTML = "";
    document.getElementById("esveUncChart").innerHTML = "";
    document.getElementById("esveExportSvgBtn").disabled = true;
    return;
  }

  document.getElementById("eRound").textContent = `${snap.round} / 4`;
  document.getElementById("eUnc").textContent = `${(snap.epistemic.mean_uncertainty * 100).toFixed(1)}%`;
  document.getElementById("eErased").textContent = snap.counts.erased;
  document.getElementById("eMutated").textContent = snap.counts.mutated;
  document.getElementById("eBorn").textContent = snap.counts.born;
  document.getElementById("eExplore").textContent = snap.counts.explore;
  document.getElementById("esveExportSvgBtn").disabled = false;

  const logLines = [
    `[${snap.round_name}] (${snap.epistemic.round_total_ms} ms, K=${snap.num_futures})`,
    ...snap.actions_log,
    `共識一致率：${(snap.epistemic.agreement_ratio * 100).toFixed(1)}%｜活躍筆畫：${snap.epistemic.total_active}`,
  ];
  document.getElementById("esveActionLog").textContent = logLines.join("\n");
  document.getElementById("esveCanvasHint").textContent =
    `正在檢視 ${snap.round_name}｜點選任一線條可拖曳紅/藍控制點介入修改，再執行下一輪觀察因果演化。`;

  // Render K parallel imagined future thumbnails
  const grid = document.getElementById("esveFuturesGrid");
  grid.innerHTML = "";
  (snap.future_thumbs_b64 || []).forEach((src, i) => {
    const img = document.createElement("img");
    img.src = src;
    img.alt = `Parallel Future #${i + 1}`;
    img.title = `平行想像未來 #${i + 1}`;
    grid.appendChild(img);
  });

  // Render Epistemic Uncertainty Convergence Chart across completed rounds
  const chart = document.getElementById("esveUncChart");
  chart.innerHTML = "";
  const cw = 280, ch = 120, pad = 22;
  chart.appendChild(el("line", { x1: pad, y1: ch - pad, x2: cw - pad, y2: ch - pad, stroke: "#334155" }));
  chart.appendChild(el("line", { x1: pad, y1: pad, x2: pad, y2: ch - pad, stroke: "#334155" }));
  const pts = esveState.rounds.map((r, i) => {
    const x = pad + (i / 3) * (cw - 2 * pad);
    const y = ch - pad - Math.min(1, r.epistemic.mean_uncertainty) * (ch - 2 * pad);
    return [x, y, r.epistemic.mean_uncertainty];
  });
  if (pts.length >= 2) {
    chart.appendChild(el("polyline", {
      points: pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" "),
      fill: "none", stroke: "#c084fc", "stroke-width": 2.4,
    }));
  }
  pts.forEach(([x, y, u], i) => {
    chart.appendChild(el("circle", { cx: x, cy: y, r: 4, fill: i === esveState.viewIdx ? "#3dd9b6" : "#c084fc" }));
    const lbl = el("text", { x: x - 8, y: ch - 6, fill: "#94a3b8", "font-size": 10 });
    lbl.textContent = `R${i + 1}`;
    chart.appendChild(lbl);
    const val = el("text", { x: x - 10, y: Math.max(12, y - 7), fill: "#e2e8f0", "font-size": 9 });
    val.textContent = `${(u * 100).toFixed(0)}%`;
    chart.appendChild(val);
  });
}

async function runEsveNextRound() {
  const overlay = document.getElementById("esveLoading");
  const loadTxt = document.getElementById("esveLoadingText");
  // Branch from currently viewed round if user stepped back and edited!
  const baseIdx = esveState.viewIdx;
  const nextRound = Math.min(4, baseIdx + 2);
  const prevSnap = baseIdx >= 0 ? esveState.rounds[baseIdx] : null;
  const k = Number(document.getElementById("esveFutures").value) || 3;
  const modelKey = document.getElementById("esveModel").value;

  overlay.classList.remove("hidden");
  loadTxt.textContent = `Round ${nextRound}/4：正在平行採樣 ${k} 條隨機未來（${modelKey}）計算共識場與擦除錯筆...`;

  try {
    const res = await fetch("/api/evolution/step", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: document.getElementById("esvePrompt").value.trim() || "戴著耳機的貓娘頭像",
        round_idx: nextRound,
        prev_strokes: prevSnap ? prevSnap.active_strokes : [],
        prev_solid_fills: prevSnap ? prevSnap.solid_fills : [],
        model_key: modelKey,
        style: "anime",
        seed: Number(document.getElementById("esveSeed").value) || 42,
        num_futures: k,
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Evolution step failed");
    }
    const snap = await res.json();
    // Truncate any stale future rounds if user branched from an earlier edited round
    esveState.rounds = esveState.rounds.slice(0, nextRound - 1);
    esveState.rounds.push(snap);
    esveState.viewIdx = esveState.rounds.length - 1;
    esveState.selectedStrokeIdx = snap.active_strokes.length > 0 ? 0 : null;
    renderEsvePanels();
    renderEsveCanvas();
  } catch (err) {
    alert(`演化步驟失敗：${err.message}`);
  } finally {
    overlay.classList.add("hidden");
  }
}

async function runEsveAllRounds() {
  const overlay = document.getElementById("esveLoading");
  const loadTxt = document.getElementById("esveLoadingText");
  const k = Number(document.getElementById("esveFutures").value) || 3;
  const modelKey = document.getElementById("esveModel").value;

  overlay.classList.remove("hidden");
  loadTxt.textContent = `正在從完全空白畫布執行完整 4 輪多未來因果演化（每輪 K=${k} 條分岔，${modelKey}）...`;

  try {
    const res = await fetch("/api/evolution/run_all", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: document.getElementById("esvePrompt").value.trim() || "戴著耳機的貓娘頭像",
        model_key: modelKey,
        style: "anime",
        seed: Number(document.getElementById("esveSeed").value) || 42,
        num_futures: k,
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Evolution run_all failed");
    }
    const data = await res.json();
    esveState.rounds = data.rounds || [];
    esveState.viewIdx = esveState.rounds.length - 1;
    const last = currentEsveSnap();
    esveState.selectedStrokeIdx = last && last.active_strokes.length > 0 ? 0 : null;
    renderEsvePanels();
    renderEsveCanvas();
  } catch (err) {
    alert(`完整演化失敗：${err.message}`);
  } finally {
    overlay.classList.add("hidden");
  }
}

const esveSvgEl = document.getElementById("esveCanvas");
esveSvgEl.addEventListener("pointermove", (ev) => {
  if (!esveState.dragInfo) return;
  const snap = currentEsveSnap();
  if (!snap) return;
  const rect = esveSvgEl.getBoundingClientRect();
  const nx = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
  const { strokeIdx, segIdx, key } = esveState.dragInfo;
  const segs = snap.active_strokes[strokeIdx].segments;
  segs[segIdx][key] = [Number(nx.toFixed(5)), Number(ny.toFixed(5))];
  if (key === "p3" && segIdx + 1 < segs.length) segs[segIdx + 1].p0 = [...segs[segIdx].p3];
  if (key === "p0" && segIdx - 1 >= 0) segs[segIdx - 1].p3 = [...segs[segIdx].p0];
  renderEsveCanvas();
});
window.addEventListener("pointerup", () => { esveState.dragInfo = null; });

document.getElementById("esveFutures").addEventListener("input", (e) => {
  document.getElementById("esveKVal").textContent = e.target.value;
});
document.getElementById("esveModel").addEventListener("change", (e) => {
  const kEl = document.getElementById("esveFutures");
  const kVal = document.getElementById("esveKVal");
  kEl.value = e.target.value === "animagine-xl-4.0" ? "2" : "3";
  kVal.textContent = kEl.value;
});
document.getElementById("esveStepBtn").addEventListener("click", runEsveNextRound);
document.getElementById("esveRunAllBtn").addEventListener("click", runEsveAllRounds);
document.getElementById("esveResetBtn").addEventListener("click", () => {
  esveState.rounds = [];
  esveState.viewIdx = -1;
  esveState.selectedStrokeIdx = null;
  renderEsvePanels();
  renderEsveCanvas();
});
document.querySelectorAll("#esveRoundBar .mode-btn").forEach((b) => {
  b.addEventListener("click", () => {
    const idx = Number(b.dataset.eround) - 1;
    if (idx >= 0 && idx < esveState.rounds.length) {
      esveState.viewIdx = idx;
      esveState.selectedStrokeIdx = esveState.rounds[idx].active_strokes.length > 0 ? 0 : null;
      renderEsvePanels();
      renderEsveCanvas();
    }
  });
});
[["esveShowHeatmap", "showHeatmap"], ["esveShowErased", "showErased"], ["esveShowGhost", "showGhost"], ["esveEditHandles", "editHandles"]].forEach(([id, prop]) => {
  document.getElementById(id).addEventListener("change", (e) => {
    esveState[prop] = e.target.checked;
    renderEsveCanvas();
  });
});
document.getElementById("esveExportSvgBtn").addEventListener("click", async () => {
  const snap = currentEsveSnap();
  if (!snap) return;
  const committed = snap.active_strokes.filter((s) => s.status !== "EXPLORE");
  const res = await fetch("/api/export_svg", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      strokes: committed,
      solid_fills: snap.solid_fills || [],
      width: snap.width || 512,
      height: snap.height || 512,
      mode: "envelope",
    }),
  });
  const blob = new Blob([await res.text()], { type: "image/svg+xml" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `vectorline_esve_round${snap.round}.svg`;
  a.click();
  URL.revokeObjectURL(a.href);
});

document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.mode = btn.dataset.mode;
    renderSubToolbar();
    if (state.mode === "playback" && state.data) {
      startPlayback(true);
    } else {
      renderCanvas();
    }
  });
});

document.querySelectorAll(".chip[data-prompt]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.getElementById("promptInput").value = btn.dataset.prompt;
    if (btn.dataset.style) document.getElementById("styleSelect").value = btn.dataset.style;
  });
});

document.getElementById("randomSeedBtn").addEventListener("click", () => {
  document.getElementById("seedInput").value = Math.floor(Math.random() * 99999);
});

[["stepsInput", "stepsVal"], ["gapSlider", "gapVal"], ["tolSlider", "tolVal"], ["solidSlider", "solidVal"]].forEach(([id, out]) => {
  const input = document.getElementById(id);
  input.addEventListener("input", () => { document.getElementById(out).textContent = input.value; });
});

document.getElementById("modelSelect").addEventListener("change", (ev) => {
  const stepsEl = document.getElementById("stepsInput");
  const stepsVal = document.getElementById("stepsVal");
  if (ev.target.value === "sd-turbo") {
    stepsEl.max = "6";
    stepsEl.value = "4";
  } else {
    stepsEl.max = "30";
    stepsEl.value = "18";
  }
  stepsVal.textContent = stepsEl.value;
});

document.getElementById("generateBtn").addEventListener("click", () => runGeneration(false));
document.getElementById("benchmarkBtn").addEventListener("click", () => runGeneration(true));
document.getElementById("exportMp4Btn").addEventListener("click", () => downloadVideo("mp4"));
document.getElementById("exportWebmBtn").addEventListener("click", () => downloadVideo("webm"));
document.getElementById("exportLayeredBtn").addEventListener("click", () => downloadSvg("layered"));
document.getElementById("exportEnvelopeBtn").addEventListener("click", () => downloadSvg("envelope"));
document.getElementById("exportCenterlineBtn").addEventListener("click", () => downloadSvg("centerline"));
document.getElementById("rerunExpBtn").addEventListener("click", () => loadExperiments(true));

checkHealth();
runGeneration(true);
