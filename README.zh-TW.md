<div align="center">

# VectorLineLab

**從 0 輸入文字生成乾淨變寬三次貝茲向量線稿 · 4 階段繪製過程 · 高畫質過程影片匯出**

[English](README.md) | **繁體中文**

<br/>

<img src="assets/demo_animagine_catgirl.gif" width="460" alt="VectorLineLab 4 階段變寬向量線稿繪製過程" />

*本機從純文字提示詞 **「戴著耳機的貓娘頭像」** 從 0 生成（RTX 5070 Laptop 8 GB + `Animagine XL 4.0`）— 174 筆變寬三次貝茲曲線、4 階段真實向量繪製過程（[下載 768×768 H.264 MP4](demo_animagine_catgirl.mp4)）。*

</div>

---

## 核心特色

1. **從 0 輸入文字生圖（雙模型切換，相容 8 GB VRAM）**
   - **`Animagine XL 4.0`（SDXL）**：針對 Danbooru 標籤與反面去陰影／去網點提示詞調優，搭配 `enable_model_cpu_offload` 與 VAE slicing/tiling，在 8 GB VRAM GPU（如 RTX 5070 Laptop）上穩定生成乾淨日系動漫線稿。
   - **`SD-Turbo`**：4 步極速預覽（熱機推論 < 1 秒）。
   - 內建中英雙語常用插畫關鍵字自動轉譯。

2. **拓撲優先變寬三次貝茲管線（Topology-First Pipeline）**
   - **Stage 0 實心黑塊分離**：透過距離變換（EDT）將大面積塗黑（瞳孔、髮影）與單線筆畫分離，避免實心塊塌縮成枯枝骨架。
   - **Stage 1–2 圖論拓撲清理與變寬擬合**：去毛刺、X/T 交點切線連續性合併、V 型尖角與微斷口吸附閉合、尖角保留分段三次貝茲 $B(t)$ 與筆壓寬度曲線 $W(t)$ 擬合。
   - **Stage 3 4 階段繪製過程**：自動推導構圖輔助線（比例框、PCA 中軸線、主體量體圓、動態弦線）→ 簡化鉛筆粗草稿 → 鄰近筆勢排序之變寬清線 → 草稿淡出與實心塊補齊。
   - **Stage 4 多格式匯出**：
     - 4 圖層過程 SVG（保留輔助線／草稿／清線／實心塊獨立 `<g>` 圖層）
     - 變寬保真 SVG（供瀏覽器 / Adobe Illustrator）
     - 可編輯中線 SVG（含 `data-widths` 筆壓中繼資料，供 Clip Studio Paint / Inkscape）
     - 768×768 / 1024×1024 過程影片（FFmpeg H.264 MP4 & VP9 WebM），實測成品見 [`demo_animagine_catgirl.mp4`](demo_animagine_catgirl.mp4)

3. **互動式 Web 編輯器與科學假說驗證儀表板（H1–H3）**
   - 可直接在畫布拖曳三次貝茲控制點 $P_0 \sim P_3$ 並即時檢視 $B(t)$ 與 $W(t)$ 方程式。
   - 內建油漆桶閉合區域填色驗證與 60 FPS 筆尖推進繪製回放。
   - 內建假說 H1（多尺度金字塔 + 退火 AABB 可微分 SDF 修復線寬塌縮，IoU 由 `2.6%` 提升至 `99.1%`）與 H2/H3 消融實驗對照表。

4. **獨創模式 — ESVE v2（筆畫空間多未來演化試錯引擎）**
   - **筆畫空間多未來共識場與不確定性熱圖**：每輪從當前向量畫布平行採樣 $K$ 條隨機未來（預設 `Animagine XL 4.0`），對銳利主軸提取乾淨三次貝茲筆畫後，於**筆畫空間**以 $K$ 未來共識場進行篩選（徹底避免像素平均造成的糊塊）——高共識鎖定為清線、分歧處以不確定性熱圖與探索草稿呈現、失去共識的舊線執行**真實擦除（`ERASE`）**。
   - **去重達爾文演化帳本與因果介入**：跨輪追蹤每筆的出生（`BORN`）、演進精修（`MUTATED`）、保留（`SURVIVED`）與擦除（`ERASED`），不確定性由 `69.8% → 19.4% → 10.6% → 7.2%` 單調收斂至約 **69 筆**精煉日系線稿；可在任意一輪拖曳貝茲控制點介入修改，讓下一輪的 $K$ 條未來順著你的改動重新演化。

<div align="center">
<img src="assets/esve_round3_preview.png" width="760" alt="ESVE 多未來共識場、擦除錯筆與認知不確定性收斂曲線" />
</div>

---

## 快速啟動

### 環境需求
- Python 3.12 + [`uv`](https://docs.astral.sh/uv/)
- NVIDIA GPU（建議 8 GB+ VRAM，PyTorch CUDA 12.8）或 CPU（速度較慢）
- `ffmpeg`（選配，用於匯出 MP4 / WebM 過程影片）

### 安裝與啟動

```bash
# 安裝依賴（會自動建立 .venv 並安裝 PyTorch cu128）
uv sync --python 3.12

# 啟動 Web 服務（Windows PowerShell）
$env:PYTHONPATH="src"; uv run python -m vector_line_lab.server

# 啟動 Web 服務（macOS / Linux）
PYTHONPATH=src uv run python -m vector_line_lab.server
```

啟動後於瀏覽器開啟：`http://127.0.0.1:8765`

---

## 測試與本機實驗重現

```bash
# 執行單元測試（含 H1 驗證、H2 拓撲消融、MP4/WebM 影片匯出）
PYTHONPATH=src uv run pytest -v

# 重新執行 H1/H2/H3 量化基準並更新 experiments_report.json
PYTHONPATH=src uv run python -m vector_line_lab.experiments
```
