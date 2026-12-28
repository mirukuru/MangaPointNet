# MangaPointNet

一个专门给漫画翻译 / 嵌字打标用的轻量小模型：**直接预测每段文字右上角第一个字正上方的落点**，同时区分框内 / 框外，并自动按日漫从右到左的阅读顺序排好序。

## 我为什么做了这东西

以前自动打标一般都是“先跑文字框检测 → 框住整段字 → 再算框的右上角”。实际用下来有几个很烦的问题：

- **连体双气泡**容易被合并成一个大框，落点直接跑偏到中间；
- **阶梯状旁白框**经常只标一个点，或者落到空白角上；
- **框外手写字 / 紧挨气泡的大字**要么被忽略，要么把旁边气泡的标点吞掉。

后来想了想，与其费劲教检测器“先画对矩形框”，不如干脆换个思路：**直接学译者鼠标点下去的那个位置**。于是就有了这个基于 CenterNet 思路的端到端关键点小模型。

## 它能干什么

- **直接出落点坐标**：输出归一化坐标 `(x, y)`，贴在每段文字右上角第一个字正上方；
- **框内 / 框外二分类**：`position_type = 1`（框内气泡/旁白框），`position_type = 2`（框外文字）；
- **自带阅读顺序**：内置递归 XY-Cut 排序（先分栏从上到下，再从右到左）；
- **CPU 也能轻松跑**：导出成单个 ONNX 文件，普通云服务器 CPU 推理大约 **0.5 秒/页**，不需要装 PyTorch，也不需要显卡；
- **开箱即用**：附带独立 CLI、FastAPI HTTP 服务和 Docker 配置，可以直接接到翻译工作台后端。

## 模型结构（简图）

```text
漫画原图 (任意分辨率)
  │  等比缩放 + 左上角对齐 Letterbox (严禁水平翻转，避免破坏日漫右上语义)
  ▼
[3, 1024, 768]
  │  Backbone: ConvNeXt-Tiny (提取 4 个尺度特征)
  ▼
FPN 多尺度融合 ──► P0 [128, 256, 192] (stride 4)
  ├── 热力图头 (Heatmap Head) ──► [2, 256, 192]  (框内 / 框外两张概率图)
  └── 偏移头   (Offset Head)  ──► [2, 256, 192]  (网格内子像素 dx, dy)
  │  3×3 NMS + 通道感知近邻抑制 + XY-Cut 排序
  ▼
有序打标点列表 [{ order, x, y, position_type, score }, ...]
```

## 快速上手

### 1. 下载模型权重

因为 ONNX 文件（约 109 MB）超过了 GitHub 单文件 100 MB 限制，权重放在本仓库的 **Releases** 页。
请从 `v0.1.0` Release 下载以下两个文件放到 `models/` 目录：

- `models/manga_point_net.onnx`
- `models/manga_point_net_meta.json`

### 2. 方式 A：命令行直接跑（最简单）

只需要装 `onnxruntime`、`numpy`、`pillow` 三个包就能用：

```bash
pip install onnxruntime numpy pillow
python cli.py ./sample.png --mode high-recall
python cli.py ./pages/ --mode balanced --out labels.json
```

### 3. 方式 B：Docker 一键起 HTTP 服务（推荐部署到服务器）

```bash
docker compose up -d --build
curl http://127.0.0.1:8000/health
```

默认只监听 `127.0.0.1:8000`（方便后端内网或 Nginx 反代调用）。如需接口鉴权，在 `docker-compose.yml` 里取消 `API_KEY` 注释即可。

### 4. 方式 C：裸机 Python 环境启动服务

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8000
```

## HTTP 接口说明

### 单页预测 `POST /predict`

```bash
curl -X POST "http://127.0.0.1:8000/predict?mode=high-recall" \
  -F "file=@0001.png"
```

常用查询参数：
- `mode`: `high-recall`（默认，宁可偶尔多标一个方便删，尽量不漏）或 `balanced`（更克制）
- `thresh`: 手动覆盖框内通道阈值（`0.01~0.99`）
- `thresh_out`: 手动覆盖框外通道阈值（默认与 `thresh` 相同）
- `same_suppress`: 同通道去重半径（默认 `2.5`）
- `inter_suppress`: 跨通道去重半径（默认 `2.0`，让框外字和紧挨的气泡都能保留）

批量预测可用 `POST /predict/batch`（字段名 `files`，单次最多 50 张）。

返回 JSON 示例：

```json
{
  "width": 1200,
  "height": 1700,
  "kept": 15,
  "in_bubble": 13,
  "out_bubble": 2,
  "mode": "high-recall",
  "thresh": 0.18,
  "thresh_out": 0.18,
  "elapsed_ms": 520.4,
  "image": "0001.png",
  "markers": [
    {
      "order": 1,
      "x": 0.883026,
      "y": 0.068014,
      "position_type": 1,
      "content": "",
      "score": 0.4828
    }
  ]
}
```

### 对接翻译工作台后端示例（Node.js）

返回字段可以直接对应常见的 MoeFlow 风格写点接口：

```js
const fd = new FormData();
fd.append("file", new Blob([imageBuffer]), filename);
const res = await fetch("http://127.0.0.1:8000/predict?mode=high-recall", {
  method: "POST",
  body: fd,
});
const { markers } = await res.json();

for (const mk of markers) {
  await fetch(`https://your-workbench.example.com/api/v1/files/${fileID}/sources`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      x: mk.x,
      y: mk.y,
      position_type: mk.position_type,
      content: "",
    }),
  });
}
```

## 用自己的数据微调 / 重训

如果你想让它更贴合自己的打标习惯，可以把数据整理成 `dataset/images/` + `dataset/annotations.jsonl`，每行一条 JSON：

```json
{"image": "page_001.jpg", "project_id": "book_01", "sample_weight": 1.0, "points": [{"x": 0.82, "y": 0.14, "position_type": 1}]}
```

- `sample_weight` 可选：如果你有一批特别高质量的校对稿，可以填 `2.0` 或 `3.0` 提高采样权重。
- 训练命令：

```bash
pip install -r requirements-train.txt
python train.py --epochs 25 --sigma 1.8 --lr 3e-4 --out-weight 1.5
```

训练完会自动挑选验证集综合最优轮次（兼顾框内与框外表现）并导出 `models/manga_point_net.onnx` 和 `models/manga_point_net_meta.json`。

## 当前版本（v0.1.0）与后续计划

这是**第一版开源预览**，权重还是基于小规模样本训练出来的，常规气泡和大部分对话基本都能点得挺准，但遇到特别少见的排版（比如大面积斜排手写框外字、极密的阶梯旁白框）偶尔还是会有漏标或误标，所以默认开了 `high-recall` 高敏模式，配合人工扫一眼删多余的点，体验最好。

后面已经在持续补更多高质量样本准备训下一版了，也会顺手考虑：
- 用更大数据量重训并发布新权重；
- 尝试更轻量的主干网络和 INT8 量化版，进一步压低服务器内存和耗时；
- 整理更完整的纠错回流微调脚本。

如果这个小工具正好也帮你省了点鼠标点击次数，欢迎点个 Star，遇到离谱的漏标/误标也欢迎提 Issue（记得贴图时注意版权和隐私）。

## License

[MIT](./LICENSE)
