# 模型权重说明

因为 ONNX 权重文件（约 109 MB）超过了 GitHub 普通仓库单文件 100 MB 的限制，这里不直接放二进制权重。

请前往本仓库的 **Releases** 页面，下载对应版本（如 `v0.1.0`）里的两个文件放到当前 `models/` 目录下：

- `manga_point_net.onnx`
- `manga_point_net_meta.json`

放好后就可以直接跑 `python cli.py` 或 `docker compose up -d --build` 了。
