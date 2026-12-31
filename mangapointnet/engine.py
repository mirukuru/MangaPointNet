"""Self-contained hybrid ONNX inference engine for MangaPointNet.

Combines three stages (CTD + Hayai-OCR enabled automatically when available):
1) MangaPointNet v3 heatmap + subpixel offset (exact top-right first-char anchor)
2) comictextdetector.pt.onnx text segmentation mask + text block detector
   - Eliminates non-text false positives (white sleeves, paper blobs, backgrounds)
   - Catches rare large titles / artistic text missed by keypoint model
3) hayai-ocr-v2.7-supernova-cjk INT8 ONNX (text verification, zero PyTorch) + same-bubble dedup
"""
import io
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import onnxruntime as ort
from PIL import Image

IN_W = 768
IN_H = 1024
STRIDE = 4
HM_W = IN_W // STRIDE
HM_H = IN_H // STRIDE
CTD_INPUT_SIZE = 1024
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# At least one real character (hiragana/katakana/kanji/letter/digit)
_REAL_CHAR_RE = re.compile(
    r"[\u3041-\u3096\u30A1-\u30FA\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF"
    r"a-zA-Z0-9\uFF10-\uFF19\uFF21-\uFF3A\uFF41-\uFF5A]"
)


def max_pool_3x3(hm: np.ndarray) -> np.ndarray:
    """Pure NumPy 3x3 max pooling for [2, H, W]."""
    c, h, w = hm.shape
    pad = np.pad(hm, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=-1.0)
    out = np.full_like(hm, -1.0)
    for dy in range(3):
        for dx in range(3):
            out = np.maximum(out, pad[:, dy:dy + h, dx:dx + w])
    return out


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> List[int]:
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0, inter / union, 0.0)
        order = order[np.where(iou <= iou_thresh)[0] + 1]
    return keep


def sort_manga_reading_order_xycut(
    boxes: list,
    min_y_gap_ratio: float = 0.025,
    min_x_gap_ratio: float = 0.015,
) -> list:
    """Recursive XY-Cut manga reading order:
    1) Split horizontally by clear Y-axis panel gutters (top -> bottom)
    2) Split vertically by X-axis gaps (right -> left)
    3) Fallback for overlapping cluster: top-right to bottom-left (-x2, y1)
    """
    if len(boxes) <= 1:
        return list(boxes)

    def g(b, k):
        return b[k] if isinstance(b, dict) else getattr(b, k)

    span_w = max(g(b, "x2") for b in boxes) - min(g(b, "x1") for b in boxes)
    span_h = max(g(b, "y2") for b in boxes) - min(g(b, "y1") for b in boxes)

    def find_y_splits(items):
        intervals = sorted((g(b, "y1"), g(b, "y2")) for b in items)
        merged = [list(intervals[0])]
        gap = max(8.0, span_h * min_y_gap_ratio)
        for y1, y2 in intervals[1:]:
            if y1 <= merged[-1][1] + gap:
                merged[-1][1] = max(merged[-1][1], y2)
            else:
                merged.append([y1, y2])
        if len(merged) <= 1:
            return None
        groups = [[] for _ in merged]
        for b in items:
            cy = (g(b, "y1") + g(b, "y2")) * 0.5
            for idx, (my1, my2) in enumerate(merged):
                if my1 <= cy <= my2:
                    groups[idx].append(b)
                    break
        return [grp for grp in groups if grp]

    def find_x_splits(items):
        intervals = sorted((g(b, "x1"), g(b, "x2")) for b in items)
        merged = [list(intervals[0])]
        gap = max(8.0, span_w * min_x_gap_ratio)
        for x1, x2 in intervals[1:]:
            if x1 <= merged[-1][1] + gap:
                merged[-1][1] = max(merged[-1][1], x2)
            else:
                merged.append([x1, x2])
        if len(merged) <= 1:
            return None
        groups = [[] for _ in merged]
        for b in items:
            cx = (g(b, "x1") + g(b, "x2")) * 0.5
            for idx, (mx1, mx2) in enumerate(merged):
                if mx1 <= cx <= mx2:
                    groups[idx].append(b)
                    break
        return [grp for grp in reversed(groups) if grp]

    def recurse(items):
        if len(items) <= 1:
            return list(items)
        ys = find_y_splits(items)
        if ys and len(ys) > 1:
            out = []
            for grp in ys:
                out.extend(recurse(grp))
            return out
        xs = find_x_splits(items)
        if xs and len(xs) > 1:
            out = []
            for grp in xs:
                out.extend(recurse(grp))
            return out
        return sorted(items, key=lambda b: (-g(b, "x2"), g(b, "y1")))

    return recurse(boxes)


def _identify_ctd_outputs(sess: ort.InferenceSession) -> Tuple[str, str]:
    blk_name = None
    seg_name = None
    for o in sess.get_outputs():
        nl = o.name.lower()
        sh = o.shape
        if "blk" in nl or (len(sh) == 3 and sh[-1] == 7):
            blk_name = o.name
        elif "seg" in nl or "mask" in nl:
            seg_name = o.name
        elif len(sh) == 4 and sh[1] == 1 and (sh[2] == 1024 or isinstance(sh[2], str)):
            seg_name = o.name
    if blk_name is None or seg_name is None:
        raise RuntimeError(f"Could not identify CTD blk/seg outputs: {[(o.name, o.shape) for o in sess.get_outputs()]}")
    return blk_name, seg_name


class MangaPointNetEngine:
    """Thread-safe hybrid inference wrapper: PointNet v3 + CTD + Hayai-OCR."""

    def __init__(
        self,
        model_path: Union[str, Path],
        meta_path: Optional[Union[str, Path]] = None,
        ctd_model_path: Optional[Union[str, Path]] = None,
        ocr_model_dir: Optional[Union[str, Path]] = None,
        ocr_variant: str = "int8",
        use_ctd: bool = True,
        use_ocr: bool = True,
        intra_threads: int = 0,
        inter_threads: int = 1,
        providers: Optional[Sequence[str]] = None,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        self.meta: Dict = {}
        if meta_path is not None:
            mp = Path(meta_path)
            if mp.exists():
                self.meta = json.loads(mp.read_text(encoding="utf-8"))

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_threads and intra_threads > 0:
            opts.intra_op_num_threads = int(intra_threads)
        if inter_threads and inter_threads > 0:
            opts.inter_op_num_threads = int(inter_threads)

        prov = list(providers) if providers else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=prov)
        self.providers = self.session.get_providers()

        # Optional comictextdetector session
        self.ctd_session: Optional[ort.InferenceSession] = None
        self.ctd_input_name = ""
        self.ctd_blk_name = ""
        self.ctd_seg_name = ""
        if use_ctd:
            cand = Path(ctd_model_path) if ctd_model_path else (self.model_path.parent / "comictextdetector.pt.onnx")
            if cand.exists():
                ctd_opts = ort.SessionOptions()
                ctd_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                if intra_threads and intra_threads > 0:
                    ctd_opts.intra_op_num_threads = int(intra_threads)
                self.ctd_session = ort.InferenceSession(str(cand), sess_options=ctd_opts, providers=prov)
                self.ctd_input_name = self.ctd_session.get_inputs()[0].name
                self.ctd_blk_name, self.ctd_seg_name = _identify_ctd_outputs(self.ctd_session)

        # Optional pure-ONNX hayai-ocr-v2.7-supernova-cjk engine (zero PyTorch)
        self.ocr = None
        self.ocr_backend = None
        self.use_ocr = False
        if use_ocr:
            cand_dir = Path(ocr_model_dir) if ocr_model_dir else (self.model_path.parent / "hayai_ocr")
            if cand_dir.is_dir():
                from .hayai_ocr_onnx import HayaiOnnxOcr
                self.ocr = HayaiOnnxOcr(
                    model_dir=cand_dir,
                    variant=ocr_variant,
                    intra_threads=intra_threads,
                    providers=prov,
                )
                self.ocr_backend = self.ocr.backend_name
                self.use_ocr = True

    def resolve_params(
        self,
        mode: str = "high-recall",
        thresh: Optional[float] = None,
        thresh_out: Optional[float] = None,
        same_suppress_px: Optional[float] = None,
        inter_suppress_px: Optional[float] = None,
    ) -> Tuple[str, float, float, float, float]:
        norm_mode = mode if mode in ("high-recall", "balanced") else "high-recall"
        if thresh is None:
            # Slightly higher base threshold when hybrid CTD+OCR gate is active (0.20 high-recall, 0.25 balanced)
            if self.ctd_session is not None:
                t_in = 0.20 if norm_mode == "high-recall" else 0.25
            elif norm_mode == "high-recall":
                t_in = float(self.meta.get("high_recall_thresh", 0.18))
            else:
                t_in = float(self.meta.get("best_thresh", 0.25))
        else:
            t_in = float(thresh)

        t_out = t_in if thresh_out is None else float(thresh_out)
        default_same = 3.0 if self.ctd_session is not None else float(self.meta.get("same_suppress_px", 2.5))
        s_sup = default_same if same_suppress_px is None else float(same_suppress_px)
        i_sup = float(self.meta.get("inter_suppress_px", 2.0)) if inter_suppress_px is None else float(inter_suppress_px)
        return norm_mode, t_in, t_out, s_sup, i_sup

    def _run_ctd(self, rgb: Image.Image) -> Tuple[np.ndarray, List[dict]]:
        orig_w, orig_h = rgb.size
        ratio = min(CTD_INPUT_SIZE / orig_h, CTD_INPUT_SIZE / orig_w)
        new_w = max(1, int(round(orig_w * ratio)))
        new_h = max(1, int(round(orig_h * ratio)))
        canvas = Image.new("RGB", (CTD_INPUT_SIZE, CTD_INPUT_SIZE), (0, 0, 0))
        canvas.paste(rgb.resize((new_w, new_h), Image.BILINEAR), (0, 0))
        inp = np.transpose(np.asarray(canvas, dtype=np.float32) / 255.0, (2, 0, 1))[None, ...]

        blk_out, seg_out = self.ctd_session.run(
            [self.ctd_blk_name, self.ctd_seg_name],
            {self.ctd_input_name: inp},
        )
        blk = np.asarray(blk_out, dtype=np.float32)
        if blk.ndim == 3:
            blk = blk[0]
        coord_max = float(np.max(blk[:, :4])) if blk.size else 0.0
        scale_factor = float(CTD_INPUT_SIZE) if coord_max <= 1.5 else 1.0

        seg = np.asarray(seg_out, dtype=np.float32)
        while seg.ndim > 2:
            seg = seg[0]
        if float(seg.min()) < -0.05 or float(seg.max()) > 1.05:
            seg = 1.0 / (1.0 + np.exp(-np.clip(seg, -30.0, 30.0)))
        seg_h, seg_w = seg.shape
        sh_crop = max(1, int(round(new_h * seg_h / CTD_INPUT_SIZE)))
        sw_crop = max(1, int(round(new_w * seg_w / CTD_INPUT_SIZE)))
        seg_map = np.clip(seg[:sh_crop, :sw_crop], 0.0, 1.0)

        boxes: List[dict] = []
        if blk.ndim == 2 and blk.shape[1] >= 7 and blk.shape[0] > 0:
            obj_conf = blk[:, 4]
            scores = obj_conf * np.maximum(blk[:, 5], blk[:, 6])
            # Keep candidates down to 0.15 so artistic big titles can be rescued by the Hayai-OCR real-text gate
            mask = (obj_conf >= 0.15) & (scores >= 0.15)
            sel = blk[mask]
            sel_scores = scores[mask]
            if len(sel) > 0:
                cx = sel[:, 0] * scale_factor
                cy = sel[:, 1] * scale_factor
                bw = sel[:, 2] * scale_factor
                bh = sel[:, 3] * scale_factor
                boxes_1024 = np.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=1)
                for idx in nms_xyxy(boxes_1024, sel_scores, iou_thresh=0.45):
                    x1 = float(np.clip(boxes_1024[idx, 0] / new_w, 0.0, 0.999))
                    y1 = float(np.clip(boxes_1024[idx, 1] / new_h, 0.0, 0.999))
                    x2 = float(np.clip(boxes_1024[idx, 2] / new_w, x1 + 0.002, 1.0))
                    y2 = float(np.clip(boxes_1024[idx, 3] / new_h, y1 + 0.002, 1.0))
                    if (x2 - x1) < 0.008 or (y2 - y1) < 0.008:
                        continue
                    boxes.append({
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "score": float(sel_scores[idx]),
                        "obj": float(sel[idx, 4]),
                    })
        return seg_map, boxes

    def _seg_stats(self, seg_map: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float]:
        sh, sw = seg_map.shape
        ix1 = int(np.clip(np.floor(x1 * sw), 0, sw - 1))
        iy1 = int(np.clip(np.floor(y1 * sh), 0, sh - 1))
        ix2 = int(np.clip(np.ceil(x2 * sw), ix1 + 1, sw))
        iy2 = int(np.clip(np.ceil(y2 * sh), iy1 + 1, sh))
        win = seg_map[iy1:iy2, ix1:ix2]
        if win.size == 0:
            return 0.0, 0.0
        return float(win.max()), float(np.mean(win > 0.25))

    def _ocr_has_real_text(self, rgb_arr: np.ndarray, box_norm: Tuple[float, float, float, float]) -> Tuple[bool, str]:
        if self.ocr is None:
            return True, ""
        h, w = rgb_arr.shape[:2]
        x1, y1, x2, y2 = box_norm
        bw_px = (x2 - x1) * w
        bh_px = (y2 - y1) * h
        pad_x = min(20, max(6, int(bw_px * 0.10)))
        pad_y = min(20, max(6, int(bh_px * 0.10)))
        ix1 = max(0, int(np.floor(x1 * w)) - pad_x)
        iy1 = max(0, int(np.floor(y1 * h)) - pad_y)
        ix2 = min(w, int(np.ceil(x2 * w)) + pad_x)
        iy2 = min(h, int(np.ceil(y2 * h)) + pad_y)
        if ix2 - ix1 < 8 or iy2 - iy1 < 8:
            return False, ""
        crop_pil = Image.fromarray(rgb_arr[iy1:iy2, ix1:ix2], mode="RGB")
        try:
            txt = str(self.ocr(crop_pil) or "").strip()
        except Exception:
            return False, ""
        return bool(_REAL_CHAR_RE.search(txt)), txt

    def _match_ctd_box(self, x: float, y: float, boxes: List[dict]) -> int:
        """Find best matching ctd_box index containing or just below top-right anchor (x, y)."""
        best_i = -1
        best_d = 1e9
        for i, b in enumerate(boxes):
            # Markers sit right above the first character, so allow larger margin below y (i.e. b['y1'] slightly > y)
            if (b["x1"] - 0.025) <= x <= (b["x2"] + 0.030) and (b["y1"] - 0.045) <= y <= (b["y2"] + 0.020):
                cx = (b["x1"] + b["x2"]) * 0.5
                cy = (b["y1"] + b["y2"]) * 0.5
                d = (x - cx) ** 2 + (y - cy) ** 2
                if d < best_d:
                    best_d = d
                    best_i = i
        return best_i

    def _anchor_from_seg(self, seg_map: np.ndarray, b: dict) -> Tuple[float, float]:
        sh, sw = seg_map.shape
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        ix1 = int(np.clip(np.floor(x1 * sw), 0, sw - 1))
        iy1 = int(np.clip(np.floor(y1 * sh), 0, sh - 1))
        ix2 = int(np.clip(np.ceil(x2 * sw), ix1 + 1, sw))
        iy2 = int(np.clip(np.ceil(y2 * sh), iy1 + 1, sh))
        win = seg_map[iy1:iy2, ix1:ix2]
        ys, xs = np.where(win > 0.30)
        if xs.size >= 8:
            gx_right = float(np.percentile(xs, 92))
            near_r = ys[xs >= gx_right - max(3.0, 0.22 * win.shape[1])]
            gy_top = float(np.percentile(near_r, 8)) if near_r.size >= 3 else float(np.percentile(ys, 8))
            ax = float(np.clip((ix1 + gx_right) / sw, 0.005, 0.995))
            ay = float(np.clip((iy1 + gy_top) / sh - 0.008, 0.005, 0.995))
            return ax, ay
        return float(np.clip(x2 - 0.008, 0.005, 0.995)), float(np.clip(y1 - 0.006, 0.005, 0.995))

    def _classify_inout_ring(self, gray_arr: np.ndarray, b: dict) -> int:
        h, w = gray_arr.shape
        ix1 = max(0, int(np.floor(b["x1"] * w)))
        iy1 = max(0, int(np.floor(b["y1"] * h)))
        ix2 = min(w, int(np.ceil(b["x2"] * w)))
        iy2 = min(h, int(np.ceil(b["y2"] * h)))
        pad = min(24, max(6, int(min(max(1, ix2 - ix1), max(1, iy2 - iy1)) * 0.15)))
        ox1, oy1 = max(0, ix1 - pad), max(0, iy1 - pad)
        ox2, oy2 = min(w, ix2 + pad), min(h, iy2 + pad)
        patch = gray_arr[oy1:oy2, ox1:ox2]
        if patch.size == 0:
            return 1
        return 1 if float(np.percentile(patch, 85)) >= 230.0 else 2

    def predict_image(
        self,
        img: Image.Image,
        mode: str = "high-recall",
        thresh: Optional[float] = None,
        thresh_out: Optional[float] = None,
        same_suppress_px: Optional[float] = None,
        inter_suppress_px: Optional[float] = None,
    ) -> dict:
        t0 = time.perf_counter()
        norm_mode, t_in, t_out, s_sup, i_sup = self.resolve_params(
            mode=mode,
            thresh=thresh,
            thresh_out=thresh_out,
            same_suppress_px=same_suppress_px,
            inter_suppress_px=inter_suppress_px,
        )

        rgb = img.convert("RGB")
        orig_w, orig_h = rgb.size

        ratio = min(IN_W / orig_w, IN_H / orig_h)
        new_w = max(1, int(round(orig_w * ratio)))
        new_h = max(1, int(round(orig_h * ratio)))
        lb = Image.new("RGB", (IN_W, IN_H), (0, 0, 0))
        lb.paste(rgb.resize((new_w, new_h), Image.BILINEAR), (0, 0))

        arr = (np.asarray(lb, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        inp = np.transpose(arr, (2, 0, 1))[None, ...]

        hm_prob, off_map = self.session.run(None, {"images": inp})
        hm = hm_prob[0]    # [2, 256, 192]
        off = off_map[0]   # [2, 256, 192]

        pooled = max_pool_3x3(hm)
        keep = np.zeros_like(hm, dtype=bool)
        keep[0] = (hm[0] == pooled[0]) & (hm[0] >= t_in)
        keep[1] = (hm[1] == pooled[1]) & (hm[1] >= t_out)

        candidates: List[Tuple[float, float, float, int]] = []
        for ch in range(2):
            ys, xs = np.where(keep[ch])
            for y, x in zip(ys, xs):
                candidates.append((float(hm[ch, y, x]), float(x), float(y), ch))

        candidates.sort(key=lambda t: t[0], reverse=True)
        selected: List[Tuple[float, float, int, float]] = []
        for score, gx, gy, ch in candidates:
            suppressed = False
            for sx, sy, sch, _ in selected:
                rad = s_sup if ch == sch else i_sup
                if (gx - sx) ** 2 + (gy - sy) ** 2 <= rad ** 2:
                    suppressed = True
                    break
            if not suppressed:
                selected.append((gx, gy, ch, score))

        pts = []
        for gx, gy, ch, score in selected:
            ix = int(np.clip(int(gx), 0, HM_W - 1))
            iy = int(np.clip(int(gy), 0, HM_H - 1))
            dx = float(off[0, iy, ix])
            dy = float(off[1, iy, ix])
            x_norm = float(np.clip((gx + dx) * STRIDE / (orig_w * ratio), 0.005, 0.995))
            y_norm = float(np.clip((gy + dy) * STRIDE / (orig_h * ratio), 0.005, 0.995))
            pts.append({
                "x": x_norm,
                "y": y_norm,
                "position_type": ch + 1,
                "score": score,
                "source": "pointnet",
                "ctd_idx": -1,
            })

        # Hybrid CTD + Hayai-OCR stages
        stats = {"pn_raw": len(pts), "dropped_mask": 0, "dropped_ocr": 0, "merged_line": 0, "added_ctd": 0}
        if self.ctd_session is not None:
            rgb_arr = np.asarray(rgb, dtype=np.uint8)
            gray_arr = np.asarray(rgb.convert("L"), dtype=np.uint8)
            seg_map, ctd_boxes = self._run_ctd(rgb)
            ocr_cache: Dict[int, Tuple[bool, str]] = {}

            def box_ocr(bi: int) -> Tuple[bool, str]:
                if bi not in ocr_cache:
                    b = ctd_boxes[bi]
                    ocr_cache[bi] = self._ocr_has_real_text(rgb_arr, (b["x1"], b["y1"], b["x2"], b["y2"]))
                return ocr_cache[bi]

            # Stage B & C: Text-Mask Gate (runs BEFORE Hayai-OCR to avoid blank hallucinations) + Hayai-OCR gate
            verified = []
            for p in pts:
                px, py = p["x"], p["y"]
                bi = self._match_ctd_box(px, py, ctd_boxes)
                p["ctd_idx"] = bi
                p["ocr_text"] = ""
                max_seg, _ = self._seg_stats(seg_map, px - 0.035, py - 0.015, px + 0.020, py + 0.065)
                if max_seg < 0.22 and bi < 0:
                    stats["dropped_mask"] += 1
                    continue

                if self.use_ocr:
                    if bi >= 0:
                        has_txt, ocr_txt = box_ocr(bi)
                    else:
                        has_txt, ocr_txt = self._ocr_has_real_text(
                            rgb_arr,
                            (max(0.0, px - 0.07), max(0.0, py - 0.01), min(1.0, px + 0.03), min(1.0, py + 0.11)),
                        )
                    p["ocr_text"] = ocr_txt
                    if not has_txt:
                        ctd_s = ctd_boxes[bi]["score"] if bi >= 0 else 0.0
                        if not (
                            (p["score"] >= 0.34 and max_seg >= 0.55 and bi >= 0)
                            or (p["score"] >= 0.28 and ctd_s >= 0.70 and max_seg >= 0.45)
                        ):
                            stats["dropped_ocr"] += 1
                            continue
                verified.append(p)

            # Stage D: Same-bubble horizontal dedup (merge 2-line splits within one bubble)
            verified.sort(key=lambda d: d["score"], reverse=True)
            deduped: List[dict] = []
            for p in verified:
                merged = False
                if p["position_type"] == 1:
                    for k_idx, existing in enumerate(deduped):
                        if existing["position_type"] != 1:
                            continue
                        same_box = (p["ctd_idx"] >= 0 and p["ctd_idx"] == existing["ctd_idx"])
                        dy = abs(p["y"] - existing["y"])
                        dx = abs(p["x"] - existing["x"])
                        is_dup = (same_box and dy < 0.022 and dx < 0.085) or (dy < 0.015 and dx < 0.035)
                        if is_dup:
                            # Keep rightmost point (Japanese vertical text starts right), unless score is far weaker
                            if p["x"] > existing["x"] and p["score"] >= 0.60 * existing["score"]:
                                deduped[k_idx] = p
                            stats["merged_line"] += 1
                            merged = True
                            break
                if not merged:
                    deduped.append(p)

            # Stage E: Large-title / uncovered text block fallback
            covered_boxes = set()
            for p in deduped:
                if p["ctd_idx"] >= 0:
                    covered_boxes.add(p["ctd_idx"])
                for i, b in enumerate(ctd_boxes):
                    if (b["x1"] - 0.025) <= p["x"] <= (b["x2"] + 0.030) and (b["y1"] - 0.045) <= p["y"] <= (b["y2"] + 0.020):
                        covered_boxes.add(i)

            for i, b in enumerate(ctd_boxes):
                if i in covered_boxes or b["score"] < 0.15:
                    continue
                bw_n = b["x2"] - b["x1"]
                bh_n = b["y2"] - b["y1"]
                area_n = bw_n * bh_n
                if not (area_n >= 0.0006 or max(bw_n, bh_n) >= 0.08):
                    continue
                _, seg_fill = self._seg_stats(seg_map, b["x1"], b["y1"], b["x2"], b["y2"])
                ocr_txt = ""
                if self.use_ocr:
                    has_txt, ocr_txt = box_ocr(i)
                    real_n = len(_REAL_CHAR_RE.findall(ocr_txt or ""))
                    if b["score"] >= 0.35:
                        if not has_txt and not (b["score"] >= 0.75 and seg_fill >= 0.12):
                            continue
                    else:
                        if not has_txt or real_n < 2 or seg_fill < 0.08:
                            continue
                elif b["score"] < 0.35 or seg_fill < 0.04:
                    continue
                ax, ay = self._anchor_from_seg(seg_map, b)
                if any((ax - d["x"]) ** 2 + (ay - d["y"]) ** 2 <= 0.022 ** 2 for d in deduped):
                    continue
                pt_type = self._classify_inout_ring(gray_arr, b)
                deduped.append({
                    "x": ax,
                    "y": ay,
                    "position_type": pt_type,
                    "score": float(b["score"]),
                    "source": "ctd_fallback",
                    "ctd_idx": i,
                    "ocr_text": ocr_txt,
                })
                stats["added_ctd"] += 1

            pts = deduped

        items = []
        for p in pts:
            x_norm = round(float(p["x"]), 6)
            y_norm = round(float(p["y"]), 6)
            px = x_norm * orig_w
            py = y_norm * orig_h
            items.append({
                "x1": max(0.0, px - 20.0),
                "y1": max(0.0, py - 20.0),
                "x2": min(float(orig_w), px + 20.0),
                "y2": min(float(orig_h), py + 20.0),
                "x": x_norm,
                "y": y_norm,
                "position_type": int(p["position_type"]),
                "score": round(float(p["score"]), 4),
                "content": "",
                "ocr_text": p.get("ocr_text", ""),
            })

        ordered = sort_manga_reading_order_xycut(items) if items else []
        markers = [
            {
                "order": idx,
                "x": it["x"],
                "y": it["y"],
                "position_type": it["position_type"],
                "content": "",
                "score": it["score"],
                "ocr_text": it.get("ocr_text", ""),
            }
            for idx, it in enumerate(ordered, start=1)
        ]

        n_in = sum(1 for m in markers if m["position_type"] == 1)
        n_out = len(markers) - n_in
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "width": orig_w,
            "height": orig_h,
            "kept": len(markers),
            "in_bubble": n_in,
            "out_bubble": n_out,
            "mode": norm_mode,
            "thresh": round(t_in, 4),
            "thresh_out": round(t_out, 4),
            "hybrid": self.ctd_session is not None,
            "ocr": self.use_ocr,
            "ocr_backend": self.ocr_backend,
            "stats": stats,
            "elapsed_ms": elapsed_ms,
            "markers": markers,
        }

    def predict_bytes(self, raw: bytes, **kwargs) -> dict:
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            return self.predict_image(im, **kwargs)

    def predict_path(self, path: Union[str, Path], **kwargs) -> dict:
        p = Path(path)
        with Image.open(p) as im:
            res = self.predict_image(im, **kwargs)
        res["image"] = p.name
        return res
