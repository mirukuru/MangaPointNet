# MangaPointNet

一个专门给漫画翻译 / 嵌字打标用的轻量工具：**直接预测每段文字右上角第一个字正上方的落点**，同时区分框内 / 框外，并自动按日漫从右到左的阅读顺序排好序。

## 我为什么做了这东西

以前自动打标一般都是“先跑文字框检测 → 框住整段字 → 再算框的右上角”。实际用下来有几个很烦的问题：

- **连体双气泡**容易被合并成一个大框，落点直接跑偏到中间；
- **阶梯状旁白框**经常只标一个点，或者落到空白角上；
- **框外手写字 / 紧挨气泡的大字**要么被忽略，要么把旁边气泡的标点吞掉。

后来想了想，与其费劲教检测器“先画对矩形框”，不如直接学译者鼠标点下去的那个位置。到了 **v0.2.0** 接上了文本检测掩码和 OCR 做二次确认——基本治好了把空白画框、白色衣袖误标成点的问题；到了 **v0.3.0** 又把 OCR 换成了纯 ONNX 的 **Hayai-OCR v2.7（INT8）**，**彻底甩掉了 PyTorch 和 Transformers**，全栈 CPU 离线就能跑。

## 它能干什么

- **直接出落点坐标**：输出归一化坐标 `(x, y)`，贴在每段文字右上角第一个字正上方；
- **纯 ONNX 三锁核验（v0.3.0 升级）**：`MangaPointNet` + `comictextdetector` 文本掩码 + `Hayai-OCR v2.7` INT8 实字校验，零 PyTorch、启动无需联网拉权重，返回 JSON 还顺带输出 `ocr_text`；
- **框内 / 框外二分类**：`position_type = 1`（框内气泡/旁白框），`position_type = 2`（框外文字）；
- **自带分格感知阅读顺序（v0.4.0 升级）**：自动识别白底/黑底分格与跨格沟槽，内置轻量 MLP 排序（`models/reading_order_mlp.json`，纯 NumPy，已随仓库附带），大幅减少复杂排版的左右乱跳；
- **轻量好部署**：100% 运行在 ONNX Runtime（CPU），配独立 CLI、FastAPI HTTP 服务和 Docker（2GB 内存限制就能稳跑）。

## 模型结构（三阶段纯 ONNX 流水线）

```text
漫画原图 (任意分辨率)
  │
  ├── ① MangaPointNet (ConvNeXt-Tiny + FPN + Heatmap/Offset 双头)
  │      └─► 直接预测“右上角第一个字上方”的候选落点与框内/框外概率
  │
  ├── ② comictextdetector.pt.onnx (可选 · 文本分割掩码 + 文字块检测)
  │      └─► 过滤空白/衣袖/背景误检 + 补全部分大标题/艺术字候选
  │
  └── ③ Hayai-OCR v2.7 INT8 ONNX (可选 · 实字/拟声词校验) + 分格感知 MLP 阅读顺序排序
         └─► 有真字才落点，输出 [{ order, x, y, position_type, score, ocr_text }, ...]
```

## 让 AI Agent 帮你一键部署

不太熟悉命令行 / Docker 也没关系，把下面这段提示词直接复制给你的 AI 编码 Agent（如 Claude Code、Cursor、Antigravity、Codex 等），它会自动帮你拉代码、下权重、起服务并做自检；如果只想要独立服务、不需要接工作台后端，删掉第 5 步即可。

```text
请帮我部署开源项目 MangaPointNet（https://github.com/mirukuru/MangaPointNet），并按以下步骤完成验收：

1. 拉取仓库
   - 在合适目录执行 `git clone https://github.com/mirukuru/MangaPointNet.git`（若目录已存在则 `git pull` 拉取最新代码），并进入该目录。

2. 下载全部模型权重（并校验每个文件存在且非空）
   - 本项目自有权重：从 `https://github.com/mirukuru/MangaPointNet/releases/latest` 下载以下 2 个文件放到 `models/`：
     * `manga_point_net.onnx`
     * `manga_point_net_meta.json`
   - Hayai-OCR INT8 ONNX 权重（Apache-2.0）：从 `https://huggingface.co/perennialtech/hayai-ocr-v2.7-supernova-cjk-onnx/resolve/main/` 下载以下 6 个文件放到 `models/hayai_ocr/`：
     * `hayai_prefill_int8.onnx`
     * `hayai_decode_int8.onnx`
     * `hayai_onnx_config.json`
     * `tokenizer.json`
     * `tokenizer_config.json`
     * `pos_embedding.npy`
   - comic-text-detector ONNX 权重（GPL-3.0）：前往 `https://github.com/dmMaze/comic-text-detector/releases` 下载 `comictextdetector.pt.onnx` 放到 `models/comictextdetector.pt.onnx`（若网络受限或找不到资产链接，提示我手动提供文件，或明确告知缺少它时会降级运行）。

3. 自动选择部署方式并启动服务
   - 优先检查是否安装了 Docker 与 Docker Compose；若有，使用 `docker compose up -d --build` 启动（默认仅监听 `127.0.0.1:8000`，内存上限 2GB）。
   - 若没有 Docker，则创建 Python 3.10+ 虚拟环境 `.venv`，执行 `pip install -r requirements.txt`（无需安装 PyTorch），再用 `uvicorn server:app --host 127.0.0.1 --port 8000` 启动。
   - 顺便问我是否需要启用 `API_KEY` 鉴权，以及是否需要配置成后台守护服务。

4. 验收自检
   - 请求 `http://127.0.0.1:8000/health`，确认返回 `"status": "ok"`、`"hybrid": true`、`"ocr": true`、`"ocr_backend": "hayai-ocr-v2.7-supernova-cjk-int8"`（若跳过可选权重则如实说明实际返回值）。
   - 如果我本地有测试漫画图片，帮我调用一次 `POST http://127.0.0.1:8000/predict?mode=high-recall`，汇报 `kept`、`elapsed_ms` 以及前几条 `markers`（含 `x`、`y`、`position_type`、`ocr_text`）。

5. （可选）对接我的翻译工作台后端
   - 服务跑通后，先向我确认翻译工作台后端代码路径、技术栈（如 MoeFlow 风格或自建后端）以及希望在什么时机触发自动打标。
   - 读取对应接口代码后，帮我接入调用 `POST http://127.0.0.1:8000/predict?mode=high-recall`（若启用了 `API_KEY` 则附带 `X-API-Key` 请求头），并将返回的 `{ x, y, position_type, content: "" }` 写入工作台标点接口。
   - 安全要求：未启用鉴权时不要把 8000 端口暴露到公网 `0.0.0.0`；修改我现有生产配置或重启线上服务前必须先向我确认。
```

## 快速上手

### 1. 准备模型权重

1. **本项目自有权重**（从本仓库 **Releases `v0.4.0`** 下载，放到 `models/`）：
   - `models/manga_point_net.onnx`（v4 主模型）
   - `models/manga_point_net_meta.json`
   - （阅读顺序轻量权重 `models/reading_order_mlp.json` 仅约 51 KB，已直接随仓库附带，无需额外下载。）
2. **第三方可选权重**（本仓库不镜像，请直接从官方源下载；详见 [`models/README.md`](./models/README.md)）：
   - **Hayai-OCR INT8 ONNX**：前往 [`perennialtech/hayai-ocr-v2.7-supernova-cjk-onnx`](https://huggingface.co/perennialtech/hayai-ocr-v2.7-supernova-cjk-onnx) 下载 6 个文件放到 `models/hayai_ocr/`：
     ```bash
     mkdir -p models/hayai_ocr
     BASE="https://huggingface.co/perennialtech/hayai-ocr-v2.7-supernova-cjk-onnx/resolve/main"
     for f in hayai_prefill_int8.onnx hayai_decode_int8.onnx hayai_onnx_config.json tokenizer.json tokenizer_config.json pos_embedding.npy; do
       curl -L --fail -o "models/hayai_ocr/$f" "$BASE/$f"
     done
     ```
   - **comic-text-detector ONNX**：前往 [`dmMaze/comic-text-detector`](https://github.com/dmMaze/comic-text-detector) 获取 `comictextdetector.pt.onnx` 放到 `models/`。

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
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8000
```

（已经不需要再装 `torch` 了！）

## HTTP 接口说明

### 健康检查 `GET /health`

会返回当前加载的模型名、是否启用 `hybrid` / `ocr`、`ocr_backend`（如 `hayai-ocr-v2.7-supernova-cjk-int8`），以及 `order_backend`（如 `panel_mlp_json`）。

### 单页预测 `POST /predict`

```bash
curl -X POST "http://127.0.0.1:8000/predict?mode=high-recall" \
  -F "file=@0001.png"
```

常用查询参数：
- `mode`: `high-recall`（默认，尽量不漏）或 `balanced`（更克制）
- `thresh`: 手动覆盖框内通道阈值（`0.01~0.99`）
- `thresh_out`: 手动覆盖框外通道阈值（默认与 `thresh` 相同）
- `same_suppress`: 同通道去重半径（混合模式下默认 `3.0`）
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
  "thresh": 0.2,
  "thresh_out": 0.2,
  "hybrid": true,
  "ocr": true,
  "ocr_backend": "hayai-ocr-v2.7-supernova-cjk-int8",
  "order_backend": "panel_mlp_json",
  "elapsed_ms": 480.2,
  "image": "0001.png",
  "markers": [
    {
      "order": 1,
      "x": 0.883026,
      "y": 0.068014,
      "position_type": 1,
      "content": "",
      "score": 0.4828,
      "ocr_text": "あっはい"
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

- **v0.4.0**：主落点模型扩充数据重训升级至 **v4**；新增分格感知 + 轻量 MLP 阅读顺序排序引擎（纯 NumPy，`models/reading_order_mlp.json` 已随仓库附带）；新增嵌套套娃框去重与结合文本掩码的非文字暗线隔断保护，进一步避免连体双气泡误合并。
- **v0.3.1**：修复切换 Hayai-OCR 后在部分特殊场景下的误标问题（收严无文字框区域的掩码与单字幻觉噪点过滤、新增框外日文纯拟声词过滤并保留实意手写/叹气、收紧低分兜底补标），同时加入连体双气泡隔线保护避免误合并。
- **v0.3.0**：OCR 切换到纯 ONNX 的 `hayai-ocr-v2.7-supernova-cjk`（INT8），移除 PyTorch / Transformers 依赖，离线可跑、Docker 内存限制降至 2GB，输出新增 `ocr_text` 字段；补全第三方开源组件致谢与协议说明。
- **v0.2.0**：扩充数据重训主模型，新增文本掩码 + OCR 校验，准确率大幅提升，基本告别背景误标。
- **v0.1.0**：初版开源预览（纯关键点模型 + XY-Cut 排序 + FastAPI/Docker）。

如果这个小工具正好也帮你省了点鼠标点击次数，欢迎点个 Star，遇到离谱的漏标/误标也欢迎提 Issue（贴图时注意版权和隐私哦）。

## 致谢与第三方组件

- **Hayai-OCR**：OCR 推理契约与 INT8 ONNX 模型来自 [`NopeNopeGuy/hayai-ocr`](https://github.com/NopeNopeGuy/hayai-ocr) / [`perennialtech/hayai-ocr-v2.7-supernova-cjk-onnx`](https://huggingface.co/perennialtech/hayai-ocr-v2.7-supernova-cjk-onnx)（Apache-2.0）。
- **comic-text-detector**：可选的文本分割掩码与文字块检测模型来自 [`dmMaze/comic-text-detector`](https://github.com/dmMaze/comic-text-detector)（GPL-3.0）。

完整的第三方协议边界说明见 [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md)。

## License

本项目自有代码与模型权重采用 [MITNC-1.1 (MIT + No Capture License)](./LICENSE)（`SPDX-License-Identifier: LicenseRef-MITNC-1.1-Custom`，源码可用非 OSI 开源协议；含附加排除条款，详见 `LICENSE`）：对普通开发者和用户基本等同 MIT，仅排除满足条款中不对称 AI 限制/门控条件的实体及其采集与训练管线。

第三方组件与模型权重（`Hayai-OCR`、`comic-text-detector` 等）仍遵循其各自原有的开源协议，详见 [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md)。
