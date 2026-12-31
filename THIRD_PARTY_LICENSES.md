# Third-Party Licenses & Notices

This repository's own original source code and model weights (`manga_point_net.onnx` and `manga_point_net_meta.json`) are licensed under [`LICENSE`](./LICENSE) (`LicenseRef-MITNC-1.1-Custom`).

The optional/integrated third-party open-source components referenced by this project remain governed by their respective upstream licenses and are **NOT** subject to this repository's `MITNC-1.1-Custom` license. Third-party model weights are not mirrored or redistributed in this repository or its GitHub Releases; users obtain them directly from the official upstream sources listed below.

---

## 1. Hayai-OCR (`hayai-ocr-v2.7-supernova-cjk-onnx`)

- **Upstream Code / Repository**: [NopeNopeGuy/hayai-ocr](https://github.com/NopeNopeGuy/hayai-ocr)
- **Upstream ONNX Model Weights**: [perennialtech/hayai-ocr-v2.7-supernova-cjk-onnx](https://huggingface.co/perennialtech/hayai-ocr-v2.7-supernova-cjk-onnx)
- **License**: **Apache License 2.0** ([https://www.apache.org/licenses/LICENSE-2.0](https://www.apache.org/licenses/LICENSE-2.0))
- **How it is used**:
  - `mangapointnet/hayai_ocr_onnx.py` is a pure ONNX Runtime inference wrapper adapted to the Hayai-OCR ONNX input/output contract (zero PyTorch / transformers required at runtime).
  - The INT8 ONNX model files (`hayai_prefill_int8.onnx`, `hayai_decode_int8.onnx`, `hayai_onnx_config.json`, `tokenizer.json`, `tokenizer_config.json`, `pos_embedding.npy`) are downloaded by the user directly from the official Hugging Face repository above into `models/hayai_ocr/`.
- **Notice**: Licensed under the Apache License, Version 2.0. You may not use Hayai-OCR files except in compliance with the License. Distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

---

## 2. comic-text-detector

- **Upstream Repository**: [dmMaze/comic-text-detector](https://github.com/dmMaze/comic-text-detector)
- **License**: **GNU General Public License v3.0 (GPL-3.0)** ([https://www.gnu.org/licenses/gpl-3.0.html](https://www.gnu.org/licenses/gpl-3.0.html))
- **How it is used**:
  - No source code from `comic-text-detector` is copied into this repository.
  - `comictextdetector.pt.onnx` is loaded solely as an optional external ONNX weight file obtained directly from upstream, and remains governed by GPL-3.0.
