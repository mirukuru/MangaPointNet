# 模型权重说明

因为 ONNX 权重文件比较大（超过 GitHub 单文件限制），仓库里不直接放二进制权重。

请前往本仓库的 **Releases** 页面，下载对应版本（如 `v0.2.0`）里的三个文件放到当前 `models/` 目录下：

- `manga_point_net.onnx`（关键点主模型）
- `manga_point_net_meta.json`（推荐阈值与抑制参数）
- `comictextdetector.pt.onnx`（文本分割掩码与文字块检测）

`manga-ocr` 的权重会在首次运行时自动缓存到 `~/.cache/huggingface`（Docker 已通过 `./hf-cache` 挂载持久化）。
