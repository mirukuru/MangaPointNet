# MangaPointNet

一个专门给漫画翻译 / 嵌字打标用的轻量工具：**直接预测每段文字右上角第一个字正上方的落点**，同时区分框内 / 框外，并自动按日漫从右到左的阅读顺序排好序。

## 我为什么做了这东西

以前自动打标一般都是“先跑文字框检测 → 框住整段字 → 再算框的右上角”。实际用下来有几个很烦的问题：

- **连体双气泡**容易被合并成一个大框，落点直接跑偏到中间；
- **阶梯状旁白框**经常只标一个点，或者落到空白角上；
- **框外手写字 / 紧挨气泡的大字**要么被忽略，要么把旁边气泡的标点吞掉。

后来想了想，与其费劲教检测器“先画对矩形框”，不如直接学译者鼠标点下去的那个位置。到了 **v0.2.0** 又接上了文本检测掩码和 `manga-ocr` 文字识别做二次确认——**基本做到“真有字才落点”**，之前老把空白画框、白色衣袖之类的背景误标一堆点的问题基本治好了。

## 它能干什么

- **直接出落点坐标**：输出归一化坐标 `(x, y)`，贴在每段文字右上角第一个字正上方；
- **OCR 二次核验（v0.2.0 新增）**：结合 `comictextdetector` 文本掩码与 `manga-ocr` 日文识别过滤非文字误检，顺带捞回部分大标题 / 艺术字；
- **框内 / 框外二分类**：`position_type = 1`（框内气泡/旁白框），`position_type = 2`（框外文字）；
- **自带阅读顺序**：内置递归 XY-Cut 排序（先分栏从上到下，再从右到左）；
- **CPU 就能跑**：导出成 ONNX，配独立 CLI、FastAPI HTTP 服务和 Docker，可直接接到翻译工作台后端。

## 模型结构（三阶段混合流水线）

```text
漫画原图 (任意分辨率)
  │
  ├── ① MangaPointNet (ConvNeXt-Tiny + FPN + Heatmap/Offset 双头)
  │      └─► 直接预测“右上角第一个字上方”的候选落点与框内/框外概率
  │
  ├── ② comictextdetector.pt.onnx (文本分割掩码 + 文字块检测)
  │      └─► 过滤空白/衣袖/背景误检 + 补全部分大标题/艺术字候选
  │
  └── ③ manga-ocr 日文识别校验 + 同气泡去重 + XY-Cut 阅读顺序排序
         └─► 有真字才落点，输出 [{ order, x, y, position_type, score }, ...]
```

## 快速上手

### 1. 下载模型权重

请从本仓库 **Releases** 页（`v0.2.0`）下载以下三个文件放到 `models/` 目录：

- `models/manga_point_net.onnx`
- `models/manga_point_net_meta.json`
- `models/comictextdetector.pt.onnx`

（`manga-ocr` 会在首次运行时自动缓存权重；Docker Compose 已挂载 `./hf-cache` 持久化缓存。）

### 2. 方式 A：命令行直接跑

```bash
pip install -r requirements.txt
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
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch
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
- `mode`: `high-recall`（默认，尽量不漏）或 `balanced`（更克制）
- `thresh`: 手动覆盖框内通道阈值（`0.01~0.99`）
- `thresh_out`: 手动覆盖框外通道阈值（默认与 `thresh` 相同）
- `same_suppress`: 同通道去重半径（默认 `2.5`）
- `inter_suppress`: 跨通道去重半径（默认 `2.0`）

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
  "elapsed_ms": 1820.4,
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

- `sample_weight` 可选：如果有质量更高的校对稿，可以填 `2.0` 或 `3.0` 提高采样权重。
- 训练命令：

```bash
pip install -r requirements-train.txt
python train.py --epochs 25 --sigma 1.8 --lr 3e-4 --out-weight 1.5
```

训练完会自动挑选验证集综合最优轮次（兼顾框内与框外表现）并导出 `models/manga_point_net.onnx` 和 `models/manga_point_net_meta.json`。

## 版本记录

- **v0.2.0**：扩充数据重训主模型，新增 `comictextdetector` 文本掩码 + `manga-ocr` 日文识别校验，准确率大幅提升，基本告别背景误标。
- **v0.1.0**：初版开源预览（纯关键点模型 + XY-Cut 排序 + FastAPI/Docker）。

如果这个小工具正好也帮你省了点鼠标点击次数，欢迎点个 Star，遇到离谱的漏标/误标也欢迎提 Issue（贴图时注意版权和隐私哦）。

## License

本项目自有代码与模型权重采用 [MITNC-1.1 (MIT + No Capture License)](./LICENSE)（`SPDX-License-Identifier: LicenseRef-MITNC-1.1-Custom`，源码可用非 OSI 开源协议；含附加排除条款，详见 `LICENSE`）：对普通开发者和用户基本等同 MIT，仅排除满足条款中不对称 AI 限制/门控条件的实体及其采集与训练管线。

第三方组件与模型（如 `comictextdetector`、`manga-ocr` 等）仍遵循其各自原有的开源协议。
