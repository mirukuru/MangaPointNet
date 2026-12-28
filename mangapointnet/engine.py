"""Self-contained ONNX inference engine for MangaPointNet."""
import io
import json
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
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def max_pool_3x3(hm: np.ndarray) -> np.ndarray:
    """Pure NumPy 3x3 max pooling for [2, H, W]."""
    c, h, w = hm.shape
    pad = np.pad(hm, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=-1.0)
    out = np.full_like(hm, -1.0)
    for dy in range(3):
        for dx in range(3):
            out = np.maximum(out, pad[:, dy:dy + h, dx:dx + w])
    return out


def sort_manga_reading_order_xycut(
    boxes: list,
    min_y_gap_ratio: float = 0.025,
    min_x_gap_ratio: float = 0.015,
) -> list:
    """Recursive XY-Cut manga reading order:
    1) Split horizontally by clear Y-axis panel gutters (top -> bottom)
    2) Split vertically by X-axis gaps (right -> left)
    3) Fallback for overlapping cluster: top-right to bottom-left (-x2, y1)
    Accepts dicts or objects with x1, y1, x2, y2.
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
        # Right to left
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


class MangaPointNetEngine:
    """Thread-safe ONNX Runtime inference wrapper for MangaPointNet."""

    def __init__(
        self,
        model_path: Union[str, Path],
        meta_path: Optional[Union[str, Path]] = None,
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
            if norm_mode == "high-recall":
                t_in = float(self.meta.get("high_recall_thresh", 0.18))
            else:
                t_in = float(self.meta.get("best_thresh", 0.22))
        else:
            t_in = float(thresh)

        t_out = t_in if thresh_out is None else float(thresh_out)
        s_sup = float(self.meta.get("same_suppress_px", 2.5)) if same_suppress_px is None else float(same_suppress_px)
        i_sup = float(self.meta.get("inter_suppress_px", 2.0)) if inter_suppress_px is None else float(inter_suppress_px)
        return norm_mode, t_in, t_out, s_sup, i_sup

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
        resized = rgb.resize((new_w, new_h), Image.BILINEAR)
        lb = Image.new("RGB", (IN_W, IN_H), (0, 0, 0))
        lb.paste(resized, (0, 0))

        arr = np.asarray(lb, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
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
            if suppressed:
                continue
            selected.append((gx, gy, ch, score))

        items = []
        for gx, gy, ch, score in selected:
            ix = int(np.clip(int(gx), 0, HM_W - 1))
            iy = int(np.clip(int(gy), 0, HM_H - 1))
            dx = float(off[0, iy, ix])
            dy = float(off[1, iy, ix])
            x_norm = float(np.clip((gx + dx) * STRIDE / (orig_w * ratio), 0.005, 0.995))
            y_norm = float(np.clip((gy + dy) * STRIDE / (orig_h * ratio), 0.005, 0.995))
            px = x_norm * orig_w
            py = y_norm * orig_h
            items.append({
                "x1": max(0.0, px - 20.0),
                "y1": max(0.0, py - 20.0),
                "x2": min(float(orig_w), px + 20.0),
                "y2": min(float(orig_h), py + 20.0),
                "x": round(x_norm, 6),
                "y": round(y_norm, 6),
                "position_type": ch + 1,
                "score": round(score, 4),
                "content": "",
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
