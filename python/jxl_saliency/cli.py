from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from ._reorder import num_hf_groups
from .batch import FileResult, FolderUsageError, list_jxl, reorder_folder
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
    p.add_argument("input", help="input .jxl file, or a folder of .jxl files")
    p.add_argument("output", nargs="?",
                   help="output .jxl (or output folder when INPUT is a folder; "
                        "omit only with --reorderable-check)")
    p.add_argument("--reorderable-check", action="store_true",
                   help="report whether INPUT can be reordered, then exit")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--model", default="deepgaze2e", choices=["deepgaze2e"])
    p.add_argument("--dump-map", metavar="PATH",
                   help="write the saliency heatmap as a PNG (a folder in folder mode)")
    p.add_argument("--min-benefit", type=float, default=0.15,
                   help="skip reordering below this expected-benefit score (default 0.15)")
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if Path(args.input).is_dir():
        return _main_folder(args)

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
    if Path(args.output).is_dir():
        print("error: INPUT is a file but OUTPUT is a folder", file=sys.stderr)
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


def _line(r: FileResult) -> str:
    if r.error is not None:
        return f"  {r.path}: ERROR {r.error}"
    if r.status is Status.REORDERED:
        return f"  {r.path}: reordered {r.num_groups} groups (benefit {r.benefit:.2f})"
    if r.status is Status.NO_BENEFIT:
        return f"  {r.path}: no benefit ({r.benefit:.2f}), copied unchanged"
    why = f" ({r.note})" if r.note else ""
    return f"  {r.path}: not reorderable{why}, copied unchanged"


def _main_folder(args) -> int:
    in_dir = Path(args.input)
    if args.reorderable_check:
        paths = list_jxl(in_dir)
        k = 0
        for p in paths:
            n = num_hf_groups(p.read_bytes())
            if n > 1:
                k += 1
                print(f"{p}: reorderable ({n} groups)")
            else:
                print(f"{p}: NOT reorderable (single group / non-progressive)")
        print(f"{k} of {len(paths)} reorderable")
        return 0 if k else 1

    if not args.output:
        print("error: OUTPUT folder is required when INPUT is a folder", file=sys.stderr)
        return 2
    out_dir = Path(args.output)
    if out_dir.exists() and not out_dir.is_dir():
        print("error: INPUT is a folder but OUTPUT is an existing file", file=sys.stderr)
        return 2
    if out_dir.resolve() == in_dir.resolve():
        print("error: OUTPUT folder must differ from the INPUT folder", file=sys.stderr)
        return 2
    if not list_jxl(in_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"no .jxl files in {in_dir}")
        return 0

    t0 = time.perf_counter()
    model = _make_model(args.model, args.device)
    load = time.perf_counter() - t0
    try:
        results = reorder_folder(
            in_dir, out_dir, model=model, min_benefit=args.min_benefit,
            dump_dir=Path(args.dump_map) if args.dump_map else None, verbose=args.verbose,
            on_result=lambda r: print(_line(r), flush=True))
    except FolderUsageError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    failed = sum(r.error is not None for r in results)
    reordered = sum(r.status is Status.REORDERED for r in results)
    copied = len(results) - failed - reordered
    print(f"done: {len(results)} files — {reordered} reordered, {copied} copied, "
          f"{failed} failed ({time.perf_counter() - t0:.1f} s, model load {load:.1f} s)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
