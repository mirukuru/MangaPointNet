# 模型权重说明

仓库里不直接存放二进制模型权重。完整三阶段流水线用到的权重分为以下三部分（其中第三方权重不在此仓库镜像，请直接从官方源获取，并遵循各自原有协议）：

## 1. 本项目自有权重（必需）

请前往本仓库 **Releases** 页面下载 `v0.4.0` 里的两个文件放到当前 `models/` 目录：

- `models/manga_point_net.onnx`（v4 关键点主模型）
- `models/manga_point_net_meta.json`（推荐阈值与抑制参数）

> 轻量阅读顺序排序权重 `models/reading_order_mlp.json`（约 51 KB）已直接随仓库附带，无需单独下载。

## 2. Hayai-OCR INT8 ONNX 权重（可选，强烈推荐）

用于第三阶段纯 ONNX 实字校验与 `ocr_text` 输出（零 PyTorch 依赖）。请从官方 Hugging Face 仓库 [`perennialtech/hayai-ocr-v2.7-supernova-cjk-onnx`](https://huggingface.co/perennialtech/hayai-ocr-v2.7-supernova-cjk-onnx) 获取以下 6 个文件并放到 `models/hayai_ocr/`：

- `hayai_prefill_int8.onnx`
- `hayai_decode_int8.onnx`
- `hayai_onnx_config.json`
- `tokenizer.json`
- `tokenizer_config.json`
- `pos_embedding.npy`

使用 `curl` 快速拉取示例：

```bash
mkdir -p models/hayai_ocr
BASE="https://huggingface.co/perennialtech/hayai-ocr-v2.7-supernova-cjk-onnx/resolve/main"
for f in hayai_prefill_int8.onnx hayai_decode_int8.onnx hayai_onnx_config.json tokenizer.json tokenizer_config.json pos_embedding.npy; do
  curl -L --fail -o "models/hayai_ocr/$f" "$BASE/$f"
done
```

## 3. comic-text-detector ONNX 权重（可选，推荐）

用于第二阶段文本分割掩码与文字块兜底检测。请从官方仓库 [`dmMaze/comic-text-detector`](https://github.com/dmMaze/comic-text-detector) 的 Releases / 官方分发处获取 `comictextdetector.pt.onnx` 并放到 `models/comictextdetector.pt.onnx`。

> 第三方权重协议说明详见 [`../THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md)。只放第 1 项自有权重也能跑基础关键点预测，引擎会自动检测并跳过缺失的可选阶段。
