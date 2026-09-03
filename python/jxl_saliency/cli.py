from __future__ import annotations

import argparse
import sys

from ._reorder import num_hf_groups
from .orchestrator import Status, UnsupportedGroupSize, reorder_by_saliency
from .saliency import SaliencyModel


def _make_model(name: str, device: str) -> SaliencyModel:
    if name == "deepgaze2e":
        from .models.deepgaze import DeepGazeIIE
        return DeepGazeIIE(device=device)
    raise ValueError(f"unknown model: {name}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="jxl-saliency",
        description="Losslessly reorder a JPEG XL file's progressive group order by saliency.",
    )
    p.add_argument("input")
    p.add_argument("output", nargs="?", help="output .jxl (omit only with --reorderable-check)")
    p.add_argument("--reorderable-check", action="store_true",
                   help="report whether INPUT can be reordered, then exit")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--model", default="deepgaze2e", choices=["deepgaze2e"])
    p.add_argument("--dump-map", metavar="PATH", help="write the saliency heatmap as a PNG")
    p.add_argument("--min-benefit", type=float, default=0.15,
                   help="skip reordering below this expected-benefit score (default 0.15)")
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.reorderable_check:
        n = num_hf_groups(open(args.input, "rb").read())
        if n <= 1:
            print(f"{args.input}: NOT reorderable (single group / non-progressive)")
            return 1
        print(f"{args.input}: reorderable ({n} groups)")
        return 0

    if not args.output:
        print("error: OUTPUT is required unless --reorderable-check", file=sys.stderr)
        return 2

    model = _make_model(args.model, args.device)
    try:
        res = reorder_by_saliency(
            args.input, args.output, model=model, device=args.device,
            dump_map=args.dump_map, min_benefit=args.min_benefit, verbose=args.verbose,
        )
    except UnsupportedGroupSize as e:
        print(f"{args.input}: {e}", file=sys.stderr)
        return 1
    if res.status is Status.NOT_REORDERABLE:
        print(f"{args.input}: not reorderable (single group / non-progressive)", file=sys.stderr)
        return 1
    if res.status is Status.NO_BENEFIT:
        print(f"{args.input}: no meaningful reorder benefit "
              f"(score {res.benefit:.3f}); copied unchanged")
        return 0
    print(f"wrote {args.output}: reordered {res.num_groups} groups (benefit {res.benefit:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
