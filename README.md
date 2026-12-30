# VectorLineLab

**Text-to-Clean-Vector-Lineart** 研究原型與互動式 Web 工具：從純文字輸入出發，結合本機 GPU 擴散模型（`Animagine XL 4.0` / `SD-Turbo`）與**拓撲優先變寬三次貝茲向量化管線**，產出具備真實手繪筆壓、乾淨拓撲、閉合填色分區與 **4 階段繪製過程** 的可編輯 SVG 與高畫質過程影片（MP4 / WebM）。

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
     - 768×768 / 1024×1024 過程影片（FFmpeg H.264 MP4 & VP9 WebM）

3. **互動式 Web 編輯器與科學假說驗證儀表板（H1–H3）**
   - 可直接在畫布拖曳三次貝茲控制點 $P_0 \sim P_3$ 並即時檢視 $B(t)$ 與 $W(t)$ 方程式。
   - 內建油漆桶閉合區域填色驗證與 60 FPS 筆尖推進繪製回放。
   - 內建假說 H1（多尺度金字塔 + 退火 AABB 可微分 SDF 修復線寬塌縮）與 H2/H3 消融實驗對照表。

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

---

## 專案結構

```text
vector-line-lab/
├── pyproject.toml
├── src/vector_line_lab/
│   ├── diff_renderer.py     # H1：原版固定平滑度 vs 多尺度金字塔退火 AABB 可微分渲染器
│   ├── vector_pipeline.py   # 拓撲優先變寬三次貝茲向量化、4 階段過程層、多模式 SVG 匯出
│   ├── text_to_lineart.py   # Animagine XL 4.0 / SD-Turbo 雙模型引擎與抽線淨化
│   ├── video_exporter.py    # 增量緩衝區 4 階段繪製過程影片渲染（FFmpeg MP4 / WebM）
│   ├── metrics.py           # 筆畫數、碎線率、端點閉合率、由粗到細 ρ、Chamfer、IoU
│   ├── experiments.py       # H1 / H2 / H3 自動化消融驗證腳本
│   └── server.py            # FastAPI 後端與靜態 Web 介面服務
├── web/
│   ├── index.html
│   ├── styles.css
│   └── app.js               # 60 FPS 筆尖推進動畫、互動式貝茲控制點編輯、油漆桶驗證、H1–H3 圖表
└── tests/
    └── test_pipeline.py     # 回歸與假說驗證單元測試
```
