"""Panel-aware & learned pairwise Japanese manga reading order sorter.

Pure NumPy + Pillow (ZERO PyTorch / ZERO sklearn).
- Flood-fills white or black page margins to segment manga panel boxes.
- Splits bridged panels along border-backed internal gutters.
- Computes 23-dim position_type-agnostic pairwise features (coordinates, box overlap,
  panel hierarchy, and pixel-level horizontal/vertical gutters between anchors).
- Uses an optional lightweight 2-layer MLP exported to JSON (reading_order_mlp.json)
  with Copeland ranking + adjacent swap/insertion local refinement to eliminate
  left-right zig-zagging. Falls back cleanly to panel-aware heuristic if absent.
"""
from collections import deque
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image


def _downsample_gray(gray: np.ndarray, max_w: int = 256, max_h: int = 340) -> np.ndarray:
    h, w = gray.shape
    scale = min(max_w / max(1, w), max_h / max(1, h), 1.0)
    sw = max(64, int(round(w * scale)))
    sh = max(64, int(round(h * scale)))
    if sw == w and sh == h:
        return gray
    return np.asarray(Image.fromarray(gray).resize((sw, sh), Image.BILINEAR), dtype=np.uint8)


def extract_panels(gray_small: np.ndarray) -> Tuple[List[Tuple[float, float, float, float]], bool]:
    """Extract normalized panel boxes [(x1, y1, x2, y2), ...] and is_dark_page flag."""
    sh, sw = gray_small.shape
    edge_px = np.concatenate([gray_small[0, :], gray_small[-1, :], gray_small[:, 0], gray_small[:, -1]])
    white_edge_frac = float(np.mean(edge_px >= 238))
    black_edge_frac = float(np.mean(edge_px <= 28))
    is_dark = (black_edge_frac > white_edge_frac and black_edge_frac >= 0.45)
    gutter_mask = (gray_small <= 28) if is_dark else (gray_small >= 240)

    ext = np.zeros((sh, sw), dtype=bool)
    q: deque = deque()
    for x in range(sw):
        if gutter_mask[0, x] and not ext[0, x]:
            ext[0, x] = True
            q.append((0, x))
        if gutter_mask[sh - 1, x] and not ext[sh - 1, x]:
            ext[sh - 1, x] = True
            q.append((sh - 1, x))
    for y in range(sh):
        if gutter_mask[y, 0] and not ext[y, 0]:
            ext[y, 0] = True
            q.append((y, 0))
        if gutter_mask[y, sw - 1] and not ext[y, sw - 1]:
            ext[y, sw - 1] = True
            q.append((y, sw - 1))
    while q:
        cy, cx = q.popleft()
        if cy > 0 and gutter_mask[cy - 1, cx] and not ext[cy - 1, cx]:
            ext[cy - 1, cx] = True
            q.append((cy - 1, cx))
        if cy + 1 < sh and gutter_mask[cy + 1, cx] and not ext[cy + 1, cx]:
            ext[cy + 1, cx] = True
            q.append((cy + 1, cx))
        if cx > 0 and gutter_mask[cy, cx - 1] and not ext[cy, cx - 1]:
            ext[cy, cx - 1] = True
            q.append((cy, cx - 1))
        if cx + 1 < sw and gutter_mask[cy, cx + 1] and not ext[cy, cx + 1]:
            ext[cy, cx + 1] = True
            q.append((cy, cx + 1))

    panel_mask = ~ext
    visited = np.zeros((sh, sw), dtype=bool)
    panels: List[Tuple[float, float, float, float]] = []
    min_area = int(sw * sh * 0.015)
    ys, xs = np.where(panel_mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = True
        min_x = max_x = x0
        min_y = max_y = y0
        area = 0
        while stack:
            cy, cx = stack.pop()
            area += 1
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            if cy > 0 and panel_mask[cy - 1, cx] and not visited[cy - 1, cx]:
                visited[cy - 1, cx] = True
                stack.append((cy - 1, cx))
            if cy + 1 < sh and panel_mask[cy + 1, cx] and not visited[cy + 1, cx]:
                visited[cy + 1, cx] = True
                stack.append((cy + 1, cx))
            if cx > 0 and panel_mask[cy, cx - 1] and not visited[cy, cx - 1]:
                visited[cy, cx - 1] = True
                stack.append((cy, cx - 1))
            if cx + 1 < sw and panel_mask[cy, cx + 1] and not visited[cy, cx + 1]:
                visited[cy, cx + 1] = True
                stack.append((cy, cx + 1))
        if area >= min_area and (max_x + 1 - min_x) / sw >= 0.10 and (max_y + 1 - min_y) / sh >= 0.08:
            panels.append((min_x / sw, min_y / sh, (max_x + 1) / sw, (max_y + 1) / sh))

    # Split giant bridged panels along crisp border-backed white gutters
    dark = gray_small < 95
    w2 = gray_small >= 232

    def split_bridged(p: Tuple[float, float, float, float], depth: int = 0) -> List[Tuple[float, float, float, float]]:
        if depth >= 4:
            return [p]
        px1, py1, px2, py2 = p
        ix1, iy1 = int(px1 * sw), int(py1 * sh)
        ix2, iy2 = int(px2 * sw), int(py2 * sh)
        rw, rh = ix2 - ix1, iy2 - iy1
        best = None
        if rh >= sh * 0.22:
            w_row = w2[iy1:iy2, ix1:ix2].mean(axis=1)
            d_row = dark[iy1:iy2, ix1:ix2].mean(axis=1)
            for y in range(int(rh * 0.10), int(rh * 0.90)):
                if w_row[y] >= 0.72:
                    ab = float(d_row[max(0, y - 8):max(1, y)].max()) if y > 0 else 0.0
                    bl = float(d_row[min(rh - 1, y + 1):min(rh, y + 9)].max()) if y + 1 < rh else 0.0
                    if ab >= 0.35 and bl >= 0.35:
                        sc = float(w_row[y]) + 0.6 * (ab + bl) + 0.05
                        if best is None or sc > best[0]:
                            best = (sc, "h", (iy1 + y) / sh)
        if rw >= sw * 0.22:
            w_col = w2[iy1:iy2, ix1:ix2].mean(axis=0)
            d_col = dark[iy1:iy2, ix1:ix2].mean(axis=0)
            for x in range(int(rw * 0.10), int(rw * 0.90)):
                if w_col[x] >= 0.72:
                    lf = float(d_col[max(0, x - 8):max(1, x)].max()) if x > 0 else 0.0
                    rt = float(d_col[min(rw - 1, x + 1):min(rw, x + 9)].max()) if x + 1 < rw else 0.0
                    if lf >= 0.35 and rt >= 0.35:
                        sc = float(w_col[x]) + 0.6 * (lf + rt)
                        if best is None or sc > best[0]:
                            best = (sc, "v", (ix1 + x) / sw)
        if best is None:
            return [p]
        _, kind, cut = best
        if kind == "h":
            return split_bridged((px1, py1, px2, cut), depth + 1) + split_bridged((px1, cut, px2, py2), depth + 1)
        return split_bridged((cut, py1, px2, py2), depth + 1) + split_bridged((px1, py1, cut, py2), depth + 1)

    refined: List[Tuple[float, float, float, float]] = []
    for p in panels:
        refined.extend(split_bridged(p))
    return refined, is_dark


def sort_panels_manga(panels: List[Tuple[float, float, float, float]]) -> List[Tuple[float, float, float, float]]:
    """Recursive XY-Cut on panel rectangles: top->bottom rows, right->left columns."""
    if len(panels) <= 1:
        return list(panels)

    def find_splits(ps, axis: int):
        lo_i, hi_i = (1, 3) if axis == 0 else (0, 2)
        intervals = sorted((p[lo_i] + 0.015, p[hi_i] - 0.015) for p in ps)
        merged = [list(intervals[0])]
        for a, b in intervals[1:]:
            if a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        if len(merged) <= 1:
            return None
        groups = [[] for _ in merged]
        for p in ps:
            c = (p[lo_i] + p[hi_i]) * 0.5
            bi = min(
                range(len(merged)),
                key=lambda i: 0.0 if merged[i][0] <= c <= merged[i][1] else min(abs(c - merged[i][0]), abs(c - merged[i][1])),
            )
            groups[bi].append(p)
        out = [g for g in groups if g]
        return list(reversed(out)) if axis == 1 else out

    def recurse(ps):
        if len(ps) <= 1:
            return list(ps)
        ys = find_splits(ps, 0)
        if ys and len(ys) > 1:
            return [p for g in ys for p in recurse(g)]
        xs = find_splits(ps, 1)
        if xs and len(xs) > 1:
            return [p for g in xs for p in recurse(g)]
        return sorted(ps, key=lambda p: (round(p[1], 1), -p[2]))

    return recurse(panels)


def _assign_items_to_panels(
    items: list,
    panels: List[Tuple[float, float, float, float]],
) -> List[int]:
    if not panels:
        return [0] * len(items)
    out = []
    for it in items:
        mx = float(it["x"])
        my = float(it["y"])
        best_i = 0
        best_d = 1e9
        for i, (x1, y1, x2, y2) in enumerate(panels):
            dx = 0.0 if x1 <= mx <= x2 else min(abs(mx - x1), abs(mx - x2))
            dy = 0.0 if y1 <= my <= y2 else min(abs(my - y1), abs(my - y2))
            d = dx * dx + dy * dy
            if d < best_d:
                best_d = d
                best_i = i
        out.append(best_i)
    return out


def _precompute_gutter_profiles(gray_small: np.ndarray, is_dark: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-row horizontal and per-col vertical gutter strength in [0, 1]."""
    sh, sw = gray_small.shape
    uniform = (gray_small <= 32) if is_dark else (gray_small >= 232)
    border = (gray_small >= 200) if is_dark else (gray_small < 95)

    u_row = uniform.mean(axis=1).astype(np.float32)
    b_row = border.mean(axis=1).astype(np.float32)
    h_prof = np.zeros(sh, dtype=np.float32)
    for y in range(sh):
        if u_row[y] >= 0.50:
            ab = float(b_row[max(0, y - 6):max(1, y)].max()) if y > 0 else 0.0
            bl = float(b_row[min(sh - 1, y + 1):min(sh, y + 7)].max()) if y + 1 < sh else 0.0
            h_prof[y] = float(np.clip(u_row[y] * (0.4 + 0.6 * min(ab, bl) + 0.3 * max(ab, bl)), 0.0, 1.0))

    u_col = uniform.mean(axis=0).astype(np.float32)
    b_col = border.mean(axis=0).astype(np.float32)
    v_prof = np.zeros(sw, dtype=np.float32)
    for x in range(sw):
        if u_col[x] >= 0.50:
            lf = float(b_col[max(0, x - 6):max(1, x)].max()) if x > 0 else 0.0
            rt = float(b_col[min(sw - 1, x + 1):min(sw, x + 7)].max()) if x + 1 < sw else 0.0
            v_prof[x] = float(np.clip(u_col[x] * (0.4 + 0.6 * min(lf, rt) + 0.3 * max(lf, rt)), 0.0, 1.0))

    return h_prof, v_prof


def _item_norm_box(it: dict, orig_w: int, orig_h: int) -> Tuple[float, float, float, float]:
    if "bx1" in it and "by1" in it and "bx2" in it and "by2" in it:
        return float(it["bx1"]), float(it["by1"]), float(it["bx2"]), float(it["by2"])
    if "x1" in it and "y1" in it and "x2" in it and "y2" in it and orig_w > 0 and orig_h > 0:
        return (
            float(it["x1"]) / orig_w,
            float(it["y1"]) / orig_h,
            float(it["x2"]) / orig_w,
            float(it["y2"]) / orig_h,
        )
    x, y = float(it["x"]), float(it["y"])
    return max(0.0, x - 0.025), max(0.0, y - 0.015), min(1.0, x + 0.025), min(1.0, y + 0.055)


FEATURE_DIM = 23


def compute_pair_features_matrix(
    gray_small: np.ndarray,
    is_dark: bool,
    panels_sorted: List[Tuple[float, float, float, float]],
    panel_idx: List[int],
    items: list,
    orig_w: int,
    orig_h: int,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Compute [N*(N-1), 23] pairwise feature matrix for all ordered pairs (i != j)."""
    n = len(items)
    sh, sw = gray_small.shape
    h_prof, v_prof = _precompute_gutter_profiles(gray_small, is_dark)
    boxes = [_item_norm_box(it, orig_w, orig_h) for it in items]
    n_panels = len(panels_sorted)
    n_panels_norm = min(n_panels / 10.0, 1.0)

    # Precompute panel centers & aspects
    p_cx = [(p[0] + p[2]) * 0.5 for p in panels_sorted] if panels_sorted else [0.5]
    p_cy = [(p[1] + p[3]) * 0.5 for p in panels_sorted] if panels_sorted else [0.5]
    p_asp = [
        float(np.clip((p[3] - p[1]) / max(0.05, p[2] - p[0]), 0.1, 5.0))
        for p in panels_sorted
    ] if panels_sorted else [1.33]

    xs = [float(it["x"]) for it in items]
    ys = [float(it["y"]) for it in items]

    # Precompute pixel row/col indices for gutters
    iy_arr = [int(np.clip(round(y * sh), 0, sh - 1)) for y in ys]
    ix_arr = [int(np.clip(round(x * sw), 0, sw - 1)) for x in xs]

    rows = []
    pairs = []
    for i in range(n):
        xi, yi = xs[i], ys[i]
        bxi1, byi1, bxi2, byi2 = boxes[i]
        pi = panel_idx[i]
        for j in range(n):
            if i == j:
                continue
            xj, yj = xs[j], ys[j]
            bxj1, byj1, bxj2, byj2 = boxes[j]
            pj = panel_idx[j]

            dx = xj - xi
            dy = yj - yi
            adx = abs(dx)
            ady = abs(dy)
            dist = (dx * dx + dy * dy) ** 0.5
            ux = dx / (dist + 1e-4)
            uy = dy / (dist + 1e-4)

            # Box overlap & gaps (normalized by smaller box or absolute)
            ox = max(0.0, min(bxi2, bxj2) - max(bxi1, bxj1))
            oy = max(0.0, min(byi2, byj2) - max(byi1, byj1))
            min_bw = max(1e-4, min(bxi2 - bxi1, bxj2 - bxj1))
            min_bh = max(1e-4, min(byi2 - byi1, byj2 - byj1))
            box_x_ov = ox / min_bw
            box_y_ov = oy / min_bh
            box_x_gap = max(0.0, max(bxi1, bxj1) - min(bxi2, bxj2))
            box_y_gap = max(0.0, max(byi1, byj1) - min(byi2, byj2))

            same_p = 1.0 if pi == pj else 0.0
            p_sign = 0.0 if pi == pj else (1.0 if pi < pj else -1.0)
            p_dx_c = (p_cx[pj] - p_cx[pi]) if panels_sorted else 0.0
            p_dy_c = (p_cy[pj] - p_cy[pi]) if panels_sorted else 0.0
            p_aspect = p_asp[pi] if (same_p > 0.5 and panels_sorted) else 1.33

            ylo, yhi = (iy_arr[i], iy_arr[j]) if iy_arr[i] <= iy_arr[j] else (iy_arr[j], iy_arr[i])
            if yhi - ylo >= 3:
                h_gut = float(h_prof[ylo + 1:yhi].max())
            else:
                h_gut = 0.0
            xlo, xhi = (ix_arr[i], ix_arr[j]) if ix_arr[i] <= ix_arr[j] else (ix_arr[j], ix_arr[i])
            if xhi - xlo >= 3:
                v_gut = float(v_prof[xlo + 1:xhi].max())
            else:
                v_gut = 0.0

            rows.append((
                xi, yi, xj, yj, dx, dy, adx, ady, dist, ux, uy,
                box_x_ov, box_y_ov, box_x_gap, box_y_gap,
                n_panels_norm, same_p, p_sign, p_dx_c, p_dy_c, p_aspect,
                h_gut, v_gut,
            ))
            pairs.append((i, j))

    return np.asarray(rows, dtype=np.float32), pairs


def xycut_fallback(items: list, min_y_gap_ratio: float = 0.025, min_x_gap_ratio: float = 0.015) -> list:
    if len(items) <= 1:
        return list(items)
    span_w = max(b["x2"] for b in items) - min(b["x1"] for b in items)
    span_h = max(b["y2"] for b in items) - min(b["y1"] for b in items)

    def find_splits(sub, axis):
        lo_k, hi_k, c_k = ("y1", "y2", None) if axis == 0 else ("x1", "x2", None)
        gap = max(8.0, (span_h * min_y_gap_ratio) if axis == 0 else (span_w * min_x_gap_ratio))
        intervals = sorted((b[lo_k], b[hi_k]) for b in sub)
        merged = [list(intervals[0])]
        for a, b in intervals[1:]:
            if a <= merged[-1][1] + gap:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        if len(merged) <= 1:
            return None
        groups = [[] for _ in merged]
        for it in sub:
            c = (it[lo_k] + it[hi_k]) * 0.5
            for idx, (m1, m2) in enumerate(merged):
                if m1 <= c <= m2:
                    groups[idx].append(it)
                    break
        out = [g for g in groups if g]
        return list(reversed(out)) if axis == 1 else out

    def recurse(sub):
        if len(sub) <= 1:
            return list(sub)
        ys = find_splits(sub, 0)
        if ys and len(ys) > 1:
            return [x for g in ys for x in recurse(g)]
        xs = find_splits(sub, 1)
        if xs and len(xs) > 1:
            return [x for g in xs for x in recurse(g)]
        return sorted(sub, key=lambda b: (-b["x2"], b["y1"]))

    return recurse(items)


def order_panel_heuristic(
    gray_small: np.ndarray,
    panels_sorted: List[Tuple[float, float, float, float]],
    panel_idx: List[int],
    items: list,
) -> list:
    if len(items) <= 1:
        return list(items)
    if len(panels_sorted) <= 1:
        return xycut_fallback(items)

    buckets: List[list] = [[] for _ in panels_sorted]
    for it, pi in zip(items, panel_idx):
        buckets[pi].append(it)

    out = []
    for pi, bkt in enumerate(buckets):
        if len(bkt) <= 1:
            out.extend(bkt)
            continue
        pw = panels_sorted[pi][2] - panels_sorted[pi][0]
        ph = panels_sorted[pi][3] - panels_sorted[pi][1]
        if pw * ph >= 0.45:
            out.extend(xycut_fallback(bkt))
        else:
            def rec(its):
                if len(its) <= 1:
                    return list(its)
                ys = sorted(its, key=lambda b: b["y"])
                for i in range(1, len(ys)):
                    if ys[i]["y"] - ys[i - 1]["y"] >= 0.14:
                        return rec(ys[:i]) + rec(ys[i:])
                xs = sorted(its, key=lambda b: b["x"])
                for i in range(len(xs) - 1, 0, -1):
                    if xs[i]["x"] - xs[i - 1]["x"] >= 0.045:
                        return rec(xs[i:]) + rec(xs[:i])
                return sorted(its, key=lambda b: (b["y"], -b["x"]))
            out.extend(rec(bkt))
    return out


def _decode_order_from_scores(score_mat: np.ndarray) -> List[int]:
    """Given anti-symmetric probability matrix S[i,j] in [0,1] (P(i before j)),
    find permutation maximizing sum_{a<b} S[ord[a], ord[b]] via Copeland + local search.
    """
    n = score_mat.shape[0]
    if n <= 1:
        return list(range(n))

    copeland = score_mat.sum(axis=1)
    order = sorted(range(n), key=lambda i: -float(copeland[i]))

    # Adjacent swaps + best-insertion refinement
    for _ in range(4):
        changed = False
        for k in range(n - 1):
            a, b = order[k], order[k + 1]
            if score_mat[b, a] > score_mat[a, b] + 1e-6:
                order[k], order[k + 1] = b, a
                changed = True
        if n <= 40:
            for k in range(n):
                item = order[k]
                cur = order[:k] + order[k + 1:]
                # Compute delta relative to position 0
                best_pos = 0
                best_gain = 0.0
                gain = 0.0
                for pos in range(1, n):
                    prev_it = cur[pos - 1]
                    # Moving item past prev_it swaps (item, prev_it) -> (prev_it, item)
                    gain += float(score_mat[prev_it, item] - score_mat[item, prev_it])
                    if gain > best_gain + 1e-6:
                        best_gain = gain
                        best_pos = pos
                if best_pos != k:
                    cur.insert(best_pos, item)
                    order = cur
                    changed = True
        if not changed:
            break
    return order


class MangaReadingOrderSorter:
    """Pure NumPy panel-aware + optional MLP pairwise manga reading order sorter."""

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        self.model: Optional[Dict] = None
        if model_path is not None:
            p = Path(model_path)
            if p.exists():
                self.model = json.loads(p.read_text(encoding="utf-8"))
                self._mean = np.asarray(self.model["mean"], dtype=np.float32)
                self._std = np.asarray(self.model["std"], dtype=np.float32)
                self._std = np.where(self._std < 1e-6, 1.0, self._std)
                self._layers = [
                    (np.asarray(l["W"], dtype=np.float32), np.asarray(l["b"], dtype=np.float32))
                    for l in self.model["layers"]
                ]

    @property
    def backend_name(self) -> str:
        return "panel_mlp_json" if self.model is not None else "panel_heuristic"

    def _predict_logits(self, X: np.ndarray) -> np.ndarray:
        h = (X - self._mean) / self._std
        for idx, (W, b) in enumerate(self._layers):
            h = h @ W.T + b
            if idx < len(self._layers) - 1:
                h = np.maximum(0.0, h)
        return h.squeeze(-1)

    def sort(self, gray_arr: np.ndarray, items: list) -> list:
        n = len(items)
        if n <= 1:
            return list(items)
        orig_h, orig_w = gray_arr.shape
        gray_small = _downsample_gray(gray_arr)
        raw_panels, is_dark = extract_panels(gray_small)
        panels_sorted = sort_panels_manga(raw_panels)
        panel_idx = _assign_items_to_panels(items, panels_sorted)

        if self.model is None or n > 60:
            return order_panel_heuristic(gray_small, panels_sorted, panel_idx, items)

        X, pairs = compute_pair_features_matrix(gray_small, is_dark, panels_sorted, panel_idx, items, orig_w, orig_h)
        logits = self._predict_logits(X)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

        P = np.full((n, n), 0.5, dtype=np.float32)
        for (i, j), pr in zip(pairs, probs):
            P[i, j] = float(pr)
        # Anti-symmetric consensus score matrix
        S = 0.5 * (P + (1.0 - P.T))
        np.fill_diagonal(S, 0.0)
        ord_idx = _decode_order_from_scores(S)
        return [items[i] for i in ord_idx]
