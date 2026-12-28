#!/usr/bin/env python3
"""Standalone CLI for MangaPointNet ONNX inference (no web framework required)."""
import argparse
import json
import sys
from pathlib import Path
from typing import List

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mangapointnet import MangaPointNetEngine  # noqa: E402

DEFAULT_MODEL = SCRIPT_DIR / "models" / "manga_point_net.onnx"
DEFAULT_META = SCRIPT_DIR / "models" / "manga_point_net_meta.json"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def main():
    parser = argparse.ArgumentParser(description="Predict manga marker points using MangaPointNet ONNX.")
    parser.add_argument("targets", nargs="+", help="Image path(s) or directory")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META)
    parser.add_argument("--mode", choices=("high-recall", "balanced"), default="high-recall")
    parser.add_argument("--thresh", type=float, default=None)
    parser.add_argument("--thresh-out", type=float, default=None)
    parser.add_argument("--same-suppress", type=float, default=None)
    parser.add_argument("--inter-suppress", type=float, default=None)
    parser.add_argument("--threads", type=int, default=0, help="ORT intra-op threads (0=auto)")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON file path")
    args = parser.parse_args()

    paths: List[Path] = []
    for t in args.targets:
        p = Path(t)
        if p.is_dir():
            paths.extend(sorted(x for x in p.iterdir() if x.suffix.lower() in IMAGE_EXTS))
        elif p.exists():
            paths.append(p)
        else:
            raise FileNotFoundError(f"Not found: {p}")

    engine = MangaPointNetEngine(
        model_path=args.model,
        meta_path=args.meta,
        intra_threads=args.threads,
    )
    norm_mode, t_in, t_out, s_sup, i_sup = engine.resolve_params(
        mode=args.mode,
        thresh=args.thresh,
        thresh_out=args.thresh_out,
        same_suppress_px=args.same_suppress,
        inter_suppress_px=args.inter_suppress,
    )
    print(
        f"Loaded {args.model.name} (mode={norm_mode}, thresh={t_in:.2f}, thresh_out={t_out:.2f}, "
        f"same_suppress={s_sup:.1f}, inter_suppress={i_sup:.1f})",
        file=sys.stderr,
    )

    results = []
    for p in paths:
        r = engine.predict_path(
            p,
            mode=args.mode,
            thresh=args.thresh,
            thresh_out=args.thresh_out,
            same_suppress_px=args.same_suppress,
            inter_suppress_px=args.inter_suppress,
        )
        print(
            f"{p.name}: kept={r['kept']} (in={r['in_bubble']}, out={r['out_bubble']}) [{r['elapsed_ms']:.1f}ms]",
            file=sys.stderr,
        )
        results.append(r)

    payload = results[0] if len(results) == 1 and not args.out else results
    txt = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
        print(f"Saved {len(results)} page(s) to {args.out}", file=sys.stderr)
    else:
        print(txt)


if __name__ == "__main__":
    main()
