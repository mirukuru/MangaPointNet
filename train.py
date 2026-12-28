#!/usr/bin/env python3
"""Train MangaPointNet: a CenterNet-style 2-channel keypoint heatmap + subpixel offset model.

Predicts marker coordinates directly from manga pages:
- Channel 0: inside-bubble marker points (position_type = 1), top-right above first char
- Channel 1: outside-bubble meaningful text marker points (position_type = 2)
- Offset head: subpixel (dx, dy) in [0, 1) at stride 4
"""
import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_DIR = SCRIPT_DIR / "dataset"
ANN_PATH = DATASET_DIR / "annotations.jsonl"
IMAGES_DIR = DATASET_DIR / "images"
MODELS_DIR = SCRIPT_DIR / "models"

IN_W = 768
IN_H = 1024
STRIDE = 4
HM_W = IN_W // STRIDE  # 192
HM_H = IN_H // STRIDE  # 256

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def draw_gaussian(heatmap: np.ndarray, cx: int, cy: int, sigma: float = 1.8):
    """Draw a 2D Gaussian peak (max-merged) onto heatmap[cy, cx]."""
    h, w = heatmap.shape
    radius = int(math.ceil(3 * sigma))
    x0 = max(0, cx - radius)
    x1 = min(w, cx + radius + 1)
    y0 = max(0, cy - radius)
    y1 = min(h, cy + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return
    xs = np.arange(x0, x1, dtype=np.float32) - cx
    ys = np.arange(y0, y1, dtype=np.float32) - cy
    g = np.exp(-(xs[None, :] ** 2 + ys[:, None] ** 2) / (2.0 * sigma * sigma))
    heatmap[y0:y1, x0:x1] = np.maximum(heatmap[y0:y1, x0:x1], g)


class MangaPointDataset(Dataset):
    def __init__(self, records: List[dict], is_train: bool = True, sigma: float = 1.8):
        self.records = records
        self.is_train = is_train
        self.sigma = sigma

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img_path = IMAGES_DIR / rec["image"]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        w, h = rgb.size
        pts = [
            (float(p["x"]), float(p["y"]), int(p["position_type"]) - 1)
            for p in rec["points"]
            if p["position_type"] in (1, 2)
        ]

        # Training augmentation (STRICTLY NO horizontal flip — manga markers sit top-right!)
        if self.is_train:
            if random.random() < 0.7:
                scale = random.uniform(0.94, 1.06)
                tx = random.uniform(-0.04, 0.04)
                ty = random.uniform(-0.04, 0.04)
                crop_w = w / scale
                crop_h = h / scale
                cx = w * (0.5 + tx)
                cy = h * (0.5 + ty)
                left = cx - crop_w * 0.5
                top = cy - crop_h * 0.5
                right = left + crop_w
                bottom = top + crop_h

                src_l = max(0, int(round(left)))
                src_t = max(0, int(round(top)))
                src_r = min(w, int(round(right)))
                src_b = min(h, int(round(bottom)))
                cw = max(1, int(round(right - left)))
                ch = max(1, int(round(bottom - top)))

                canvas = Image.new("RGB", (cw, ch), (255, 255, 255))
                if src_r > src_l and src_b > src_t:
                    sub = rgb.crop((src_l, src_t, src_r, src_b))
                    canvas.paste(sub, (src_l - int(round(left)), src_t - int(round(top))))
                rgb = canvas

                new_pts = []
                for px, py, cls_id in pts:
                    nx = (px * w - left) / (right - left)
                    ny = (py * h - top) / (bottom - top)
                    if 0.005 <= nx <= 0.995 and 0.005 <= ny <= 0.995:
                        new_pts.append((nx, ny, cls_id))
                pts = new_pts
                w, h = rgb.size

            if random.random() < 0.6:
                rgb = ImageEnhance.Brightness(rgb).enhance(random.uniform(0.85, 1.15))
            if random.random() < 0.6:
                rgb = ImageEnhance.Contrast(rgb).enhance(random.uniform(0.85, 1.15))

        ratio = min(IN_W / w, IN_H / h)
        new_w = max(1, int(round(w * ratio)))
        new_h = max(1, int(round(h * ratio)))
        resized = rgb.resize((new_w, new_h), Image.BILINEAR)
        lb = Image.new("RGB", (IN_W, IN_H), (0, 0, 0))
        lb.paste(resized, (0, 0))

        arr = np.asarray(lb, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(arr.transpose(2, 0, 1))

        hm = np.zeros((2, HM_H, HM_W), dtype=np.float32)
        off = np.zeros((2, HM_H, HM_W), dtype=np.float32)
        mask = np.zeros((1, HM_H, HM_W), dtype=np.float32)

        for px, py, cls_id in pts:
            gx = px * w * ratio / STRIDE
            gy = py * h * ratio / STRIDE
            ix = int(np.clip(math.floor(gx), 0, HM_W - 1))
            iy = int(np.clip(math.floor(gy), 0, HM_H - 1))
            draw_gaussian(hm[cls_id], ix, iy, sigma=self.sigma)
            off[0, iy, ix] = float(np.clip(gx - ix, 0.0, 1.0))
            off[1, iy, ix] = float(np.clip(gy - iy, 0.0, 1.0))
            mask[0, iy, ix] = 1.0

        return (
            img_t,
            torch.from_numpy(hm),
            torch.from_numpy(off),
            torch.from_numpy(mask),
            torch.tensor([w, h, ratio], dtype=torch.float32),
            idx,
        )


class ConvBNReLU(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 3, p: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, padding=p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class MangaPointNet(nn.Module):
    def __init__(self, backbone: str = "convnext_tiny", pretrained: bool = True, fpn_ch: int = 128):
        super().__init__()
        self.encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        chs = self.encoder.feature_info.channels()
        self.lat3 = nn.Conv2d(chs[3], fpn_ch, 1)
        self.lat2 = nn.Conv2d(chs[2], fpn_ch, 1)
        self.lat1 = nn.Conv2d(chs[1], fpn_ch, 1)
        self.lat0 = nn.Conv2d(chs[0], fpn_ch, 1)

        self.smooth2 = ConvBNReLU(fpn_ch, fpn_ch)
        self.smooth1 = ConvBNReLU(fpn_ch, fpn_ch)
        self.smooth0 = ConvBNReLU(fpn_ch, fpn_ch)

        self.hm_head = nn.Sequential(
            nn.Conv2d(fpn_ch, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, 1),
        )
        nn.init.constant_(self.hm_head[-1].bias, -2.19)

        self.off_head = nn.Sequential(
            nn.Conv2d(fpn_ch, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, 1),
        )

    def forward(self, x):
        c0, c1, c2, c3 = self.encoder(x)
        p3 = self.lat3(c3)
        p2 = self.smooth2(self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False))
        p1 = self.smooth1(self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False))
        p0 = self.smooth0(self.lat0(c0) + F.interpolate(p1, size=c0.shape[-2:], mode="bilinear", align_corners=False))
        hm_logits = self.hm_head(p0)
        off = torch.sigmoid(self.off_head(p0))
        return hm_logits, off


class MangaPointNetExport(nn.Module):
    """Wrapper that applies sigmoid to hm_logits for ONNX export."""
    def __init__(self, core: MangaPointNet):
        super().__init__()
        self.core = core

    def forward(self, x):
        hm_logits, off = self.core(x)
        return torch.sigmoid(hm_logits), off


def centernet_focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 2.0,
    beta: float = 4.0,
    out_weight: float = 1.5,
):
    logits_f = logits.float()
    target_f = target.float()
    pred = torch.sigmoid(logits_f).clamp(1e-6, 1.0 - 1e-6)
    pos_mask = target_f.eq(1.0).float()
    neg_mask = target_f.lt(1.0).float()
    neg_weights = torch.pow(1.0 - target_f, beta)

    ch_w = torch.tensor([1.0, out_weight], device=logits_f.device, dtype=torch.float32).view(1, 2, 1, 1)
    pos_loss = torch.log(pred) * torch.pow(1.0 - pred, alpha) * pos_mask * ch_w
    neg_loss = torch.log(1.0 - pred) * torch.pow(pred, alpha) * neg_weights * neg_mask * ch_w

    num_pos = (pos_mask * ch_w).sum()
    if num_pos == 0:
        return -neg_loss.sum()
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


def extract_peaks(
    hm_prob: np.ndarray,
    off_map: np.ndarray,
    w: float,
    h: float,
    ratio: float,
    thresh: float = 0.25,
    same_suppress_px: float = 2.5,
    inter_suppress_px: float = 2.0,
    thresh_out: float = None,
) -> List[Tuple[float, float, int, float]]:
    hm_t = torch.from_numpy(hm_prob)[None, ...]
    pooled = F.max_pool2d(hm_t, kernel_size=3, stride=1, padding=1)
    t_out = thresh if thresh_out is None else thresh_out
    keep = np.zeros_like(hm_prob, dtype=bool)
    keep[0] = (hm_t[0, 0].numpy() == pooled[0, 0].numpy()) & (hm_prob[0] >= thresh)
    keep[1] = (hm_t[0, 1].numpy() == pooled[0, 1].numpy()) & (hm_prob[1] >= t_out)

    candidates = []
    for ch in range(2):
        ys, xs = np.where(keep[ch])
        for y, x in zip(ys, xs):
            candidates.append((float(hm_prob[ch, y, x]), float(x), float(y), ch))

    candidates.sort(key=lambda t: t[0], reverse=True)
    selected = []
    for score, gx, gy, ch in candidates:
        suppressed = False
        for sx, sy, sch, _ in selected:
            rad = same_suppress_px if ch == sch else inter_suppress_px
            if (gx - sx) ** 2 + (gy - sy) ** 2 <= rad ** 2:
                suppressed = True
                break
        if suppressed:
            continue
        selected.append((gx, gy, ch, score))

    out = []
    for gx, gy, ch, score in selected:
        ix = int(np.clip(int(gx), 0, HM_W - 1))
        iy = int(np.clip(int(gy), 0, HM_H - 1))
        dx = float(off_map[0, iy, ix])
        dy = float(off_map[1, iy, ix])
        px_norm = float(np.clip((gx + dx) * STRIDE / (w * ratio), 0.002, 0.998))
        py_norm = float(np.clip((gy + dy) * STRIDE / (h * ratio), 0.002, 0.998))
        out.append((px_norm, py_norm, ch + 1, score))
    return out


def match_points(
    preds: List[Tuple[float, float, int, float]],
    gts: List[Tuple[float, float, int]],
    dist_thresh: float = 0.035,
    class_aware: bool = False,
) -> Tuple[int, int, int, List[float]]:
    used_gt = set()
    tp = 0
    dists = []
    for px, py, pt, _ in preds:
        best_j = -1
        best_d = dist_thresh
        for j, (gx, gy, gt_t) in enumerate(gts):
            if j in used_gt:
                continue
            if class_aware and pt != gt_t:
                continue
            d = math.hypot(px - gx, py - gy)
            if d <= best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            used_gt.add(best_j)
            tp += 1
            dists.append(best_d)
    return tp, len(preds) - tp, len(gts) - tp, dists


@torch.no_grad()
def evaluate(model: MangaPointNet, loader: DataLoader, records: List[dict], device: torch.device, thresh: float = 0.25):
    model.eval()
    tp_all = fp_all = fn_all = 0
    tp_cls = {1: 0, 2: 0}
    fp_cls = {1: 0, 2: 0}
    fn_cls = {1: 0, 2: 0}
    all_dists: List[float] = []

    for imgs, _, _, _, metas, idxs in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            hm_logits, off = model(imgs)
            hm_prob = torch.sigmoid(hm_logits).float().cpu().numpy()
            off_np = off.float().cpu().numpy()
        metas_np = metas.numpy()
        idxs_np = idxs.numpy()

        for b in range(len(idxs_np)):
            rec = records[int(idxs_np[b])]
            w, h, ratio = metas_np[b]
            preds = extract_peaks(hm_prob[b], off_np[b], float(w), float(h), float(ratio), thresh=thresh)
            gts = [(float(p["x"]), float(p["y"]), int(p["position_type"])) for p in rec["points"] if p["position_type"] in (1, 2)]

            tp, fp, fn, dists = match_points(preds, gts, dist_thresh=0.035, class_aware=False)
            tp_all += tp
            fp_all += fp
            fn_all += fn
            all_dists.extend(dists)

            for c in (1, 2):
                pc = [p for p in preds if p[2] == c]
                gc = [g for g in gts if g[2] == c]
                tc, fpc, fnc, _ = match_points(pc, gc, dist_thresh=0.035, class_aware=True)
                tp_cls[c] += tc
                fp_cls[c] += fpc
                fn_cls[c] += fnc

    def prf(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return p, r, f

    p, r, f1 = prf(tp_all, fp_all, fn_all)
    p1, r1, f1_1 = prf(tp_cls[1], fp_cls[1], fn_cls[1])
    p2, r2, f1_2 = prf(tp_cls[2], fp_cls[2], fn_cls[2])
    mean_d = float(np.mean(all_dists)) if all_dists else 1.0
    return {
        "p": p, "r": r, "f1": f1, "mean_dist": mean_d,
        "in": {"p": p1, "r": r1, "f1": f1_1},
        "out": {"p": p2, "r": r2, "f1": f1_2},
    }


def export_onnx(best_ckpt: Path, onnx_path: Path, backbone: str = "convnext_tiny"):
    core = MangaPointNet(backbone=backbone, pretrained=False)
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    core.load_state_dict(ckpt["model"])
    core.eval()

    wrapper = MangaPointNetExport(core).eval()
    dummy = torch.randn(1, 3, IN_H, IN_W, dtype=torch.float32)

    with torch.no_grad():
        pt_hm, pt_off = wrapper(dummy)

    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["images"],
        output_names=["hm_prob", "offset"],
        opset_version=17,
        do_constant_folding=True,
    )

    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_hm, ort_off = sess.run(None, {"images": dummy.numpy()})
    max_hm_diff = float(np.max(np.abs(pt_hm.numpy() - ort_hm)))
    max_off_diff = float(np.max(np.abs(pt_off.numpy() - ort_off)))
    size_mb = onnx_path.stat().st_size / 1024 / 1024
    print(f"Exported ONNX: {onnx_path} ({size_mb:.1f} MB) | max_hm_diff={max_hm_diff:.2e}, max_off_diff={max_off_diff:.2e}")
    return max_hm_diff, max_off_diff


def main():
    parser = argparse.ArgumentParser(description="Train MangaPointNet keypoint detector.")
    parser.add_argument("--backbone", type=str, default="convnext_tiny")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--sigma", type=float, default=1.8)
    parser.add_argument("--out-weight", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    best_ckpt = MODELS_DIR / "manga_point_net_best.pt"
    onnx_path = MODELS_DIR / "manga_point_net.onnx"

    if args.export_only:
        export_onnx(best_ckpt, onnx_path, backbone=args.backbone)
        return

    records = [json.loads(line) for line in ANN_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = [r for r in records if (IMAGES_DIR / r["image"]).exists()]

    # Group split by project_id to avoid train/val leakage
    proj_meta: Dict[str, bool] = {}
    for r in records:
        pid = r.get("project_id", r["image"])
        if pid not in proj_meta:
            proj_meta[pid] = float(r.get("sample_weight", 1.0)) > 1.0

    priority_projs = sorted(pid for pid, is_pri in proj_meta.items() if is_pri)
    regular_projs = sorted(pid for pid, is_pri in proj_meta.items() if not is_pri)
    rng = random.Random(args.seed)
    rng.shuffle(priority_projs)
    rng.shuffle(regular_projs)

    n_val_pri = min(len(priority_projs) // 2, max(1, int(round(len(priority_projs) * 0.12)))) if priority_projs else 0
    n_val_reg = min(len(regular_projs) // 2, max(1, int(round(len(regular_projs) * 0.12)))) if regular_projs else 0
    val_projs = set(priority_projs[:n_val_pri] + regular_projs[:n_val_reg])

    train_recs = [r for r in records if r.get("project_id", r["image"]) not in val_projs]
    val_recs = [r for r in records if r.get("project_id", r["image"]) in val_projs]
    if not val_recs:
        split = max(1, int(len(records) * 0.12))
        val_recs, train_recs = records[:split], records[split:]

    train_weights = [float(r.get("sample_weight", 1.0)) for r in train_recs]
    print(f"Dataset: {len(records)} pages across {len(proj_meta)} groups | Train={len(train_recs)}, Val={len(val_recs)}")

    train_ds = MangaPointDataset(train_recs, is_train=True, sigma=args.sigma)
    val_ds = MangaPointDataset(val_recs, is_train=False, sigma=args.sigma)

    sampler = WeightedRandomSampler(weights=train_weights, num_samples=len(train_recs), replacement=True)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=True,
    )

    model = MangaPointNet(backbone=args.backbone, pretrained=True).to(device)
    enc_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (enc_params if name.startswith("encoder.") else head_params).append(p)

    optimizer = torch.optim.AdamW([
        {"params": enc_params, "lr": args.lr * 0.3},
        {"params": head_params, "lr": args.lr},
    ], weight_decay=1e-4)

    warmup_epochs = 2

    def lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_epochs:
            return 0.2 + 0.8 * (ep_idx + 1) / warmup_epochs
        progress = (ep_idx - warmup_epochs) / max(1, args.epochs - warmup_epochs)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = -1.0
    best_thresh = 0.25
    high_recall_thresh = 0.20
    same_suppress_px = 2.5
    inter_suppress_px = 2.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_hm = 0.0
        run_off = 0.0
        steps = 0

        for step, (imgs, hm_gt, off_gt, mask_gt, _, _) in enumerate(train_loader, start=1):
            imgs = imgs.to(device, non_blocking=True)
            hm_gt = hm_gt.to(device, non_blocking=True)
            off_gt = off_gt.to(device, non_blocking=True)
            mask_gt = mask_gt.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                hm_logits, off_pred = model(imgs)

            loss_hm = centernet_focal_loss(hm_logits.float(), hm_gt.float(), out_weight=args.out_weight)
            denom = mask_gt.float().sum().clamp(min=1.0) * 2.0
            loss_off = (torch.abs(off_pred.float() - off_gt.float()) * mask_gt.float()).sum() / denom
            loss = (loss_hm + 1.0 * loss_off) / args.grad_accum

            loss.backward()
            run_hm += float(loss_hm.item())
            run_off += float(loss_off.item())
            steps += 1

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        val_m = evaluate(model, val_loader, val_recs, device, thresh=0.25)
        dt = time.time() - t0
        lr_cur = scheduler.get_last_lr()[1]
        val_score = 0.75 * val_m["f1"] + 0.25 * val_m["out"]["f1"]
        print(
            f"Ep {epoch:02d}/{args.epochs} ({dt:4.1f}s) lr={lr_cur:.2e} | "
            f"loss_hm={run_hm/max(1,steps):.3f} off={run_off/max(1,steps):.3f} | "
            f"Val P={val_m['p']:.3f} R={val_m['r']:.3f} F1={val_m['f1']:.3f} d={val_m['mean_dist']:.4f} | "
            f"inF1={val_m['in']['f1']:.3f} outF1={val_m['out']['f1']:.3f} score={val_score:.3f}",
            flush=True,
        )

        if val_score > best_score:
            best_score = val_score
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "val_f1": val_m["f1"],
                "val_score": best_score,
                "val_metrics": val_m,
                "in_w": IN_W,
                "in_h": IN_H,
                "stride": STRIDE,
                "sigma": args.sigma,
            }, best_ckpt)

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"\nLoaded best checkpoint from epoch {ckpt['epoch']}. Sweeping threshold...")
    best_sweep_f1 = -1.0
    best_sweep_f2 = -1.0
    best_val_out_f1 = 0.0
    for th in (0.15, 0.18, 0.20, 0.22, 0.25, 0.30, 0.35):
        m = evaluate(model, val_loader, val_recs, device, thresh=th)
        f2 = 5 * m["p"] * m["r"] / (4 * m["p"] + m["r"]) if (4 * m["p"] + m["r"]) > 0 else 0.0
        print(
            f"  thresh={th:.2f} -> P={m['p']:.3f} R={m['r']:.3f} F1={m['f1']:.3f} F2={f2:.3f} "
            f"d={m['mean_dist']:.4f} | inF1={m['in']['f1']:.3f} outF1={m['out']['f1']:.3f} outR={m['out']['r']:.3f}"
        )
        if m["f1"] > best_sweep_f1:
            best_sweep_f1 = m["f1"]
            best_val_out_f1 = m["out"]["f1"]
            best_thresh = th
        if 0.18 <= th <= 0.30 and f2 > best_sweep_f2:
            best_sweep_f2 = f2
            high_recall_thresh = th

    meta_path = MODELS_DIR / "manga_point_net_meta.json"
    meta_path.write_text(json.dumps({
        "best_thresh": float(best_thresh),
        "high_recall_thresh": float(high_recall_thresh),
        "best_val_f1": float(best_sweep_f1),
        "best_val_out_f1": float(best_val_out_f1),
        "best_val_f2": float(best_sweep_f2),
        "sigma": float(args.sigma),
        "out_weight": float(args.out_weight),
        "same_suppress_px": float(same_suppress_px),
        "inter_suppress_px": float(inter_suppress_px),
        "in_w": IN_W,
        "in_h": IN_H,
        "stride": STRIDE,
    }, indent=2), encoding="utf-8")
    print(f"Saved metadata to {meta_path} (best_thresh={best_thresh:.2f}, high_recall_thresh={high_recall_thresh:.2f})")

    export_onnx(best_ckpt, onnx_path, backbone=args.backbone)


if __name__ == "__main__":
    main()
