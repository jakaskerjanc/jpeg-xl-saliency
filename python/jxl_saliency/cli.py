from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

from ._reorder import num_hf_groups
from .batch import FileResult, FolderUsageError, list_jxl, reorder_folder
from .orchestrator import Status, UnsupportedGroupSize, reorder_by_saliency
from .models.weights import ModelSetupError
from .saliency import SaliencyModel

# Where --json output goes: the real stdout. While --json is on, everything
# else that would print to stdout (--verbose lines) is sent to stderr.
_json_out = sys.stdout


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
    p.add_argument("--json", action="store_true",
                   help="print one JSON object per file, then {\"summary\": ...}, "
                        "and nothing else on stdout (for scripts and agents)")
    return p


def _emit(obj) -> None:
    print(json.dumps(obj), file=_json_out, flush=True)


def _load_model(args) -> SaliencyModel | None:
    """The saliency model, or None after printing why it could not be loaded."""
    try:
        return _make_model(args.model, args.device)
    except (ModelSetupError, RuntimeError, OSError) as e:
        print(f"error: could not load the saliency model: {e}", file=sys.stderr)
        return None


def _row(path, output, status: str, groups: int, benefit: float, seconds: float,
         error: str | None = None, note: str | None = None) -> dict:
    return {"input": str(path), "output": None if output is None else str(output),
            "status": status, "groups": groups, "benefit": round(benefit, 4),
            "seconds": round(seconds, 3), "error": error, "note": note}


def main(argv: list[str] | None = None) -> int:
    global _json_out
    args = build_parser().parse_args(argv)
    if not args.json:
        return _main(args)
    _json_out = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        return _main(args)


def _main(args) -> int:
    if Path(args.input).is_dir():
        return _main_folder(args)

    if args.reorderable_check:
        n = num_hf_groups(open(args.input, "rb").read())
        if args.json:
            _emit({"input": args.input, "reorderable": n > 1, "groups": n})
            _emit({"summary": {"files": 1, "reorderable": int(n > 1)}})
            return 0 if n > 1 else 1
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

    t0 = time.perf_counter()
    model = _load_model(args)
    if model is None:
        return 1
    load = time.perf_counter() - t0
    try:
        res = reorder_by_saliency(
            args.input, args.output, model=model, device=args.device,
            dump_map=args.dump_map, min_benefit=args.min_benefit, verbose=args.verbose,
        )
    except UnsupportedGroupSize as e:
        if args.json:
            return _single_json(args, None, t0, load, note=str(e))
        print(f"{args.input}: {e}", file=sys.stderr)
        return 1
    if args.json:
        return _single_json(args, res, t0, load)
    if res.status is Status.NOT_REORDERABLE:
        print(f"{args.input}: not reorderable (single group / non-progressive)", file=sys.stderr)
        return 1
    if res.status is Status.NO_BENEFIT:
        print(f"{args.input}: no meaningful reorder benefit "
              f"(score {res.benefit:.3f}); copied unchanged")
        return 0
    print(f"wrote {args.output}: reordered {res.num_groups} groups (benefit {res.benefit:.3f})")
    return 0


def _single_json(args, res, t0: float, load: float, note: str | None = None) -> int:
    """--json output for one file. Not-reorderable files are not written."""
    status = Status.NOT_REORDERABLE if res is None else res.status
    written = status is not Status.NOT_REORDERABLE
    secs = time.perf_counter() - t0
    _emit(_row(args.input, args.output if written else None, status.value,
               0 if res is None else res.num_groups, 0.0 if res is None else res.benefit,
               secs - load, note=note))
    _emit({"summary": {"files": 1, "reordered": int(status is Status.REORDERED),
                       "copied": int(status is Status.NO_BENEFIT), "failed": 0,
                       "seconds": round(secs, 3), "model_load_seconds": round(load, 3)}})
    return 0 if written else 1


def _file_json(r: FileResult, out_dir: Path) -> dict:
    status = "error" if r.error is not None else r.status.value
    output = None if r.error is not None else out_dir / r.path.name
    return _row(r.path, output, status, r.num_groups, r.benefit, r.seconds,
                error=r.error, note=r.note)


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
            k += n > 1
            if args.json:
                _emit({"input": str(p), "reorderable": n > 1, "groups": n})
            elif n > 1:
                print(f"{p}: reorderable ({n} groups)")
            else:
                print(f"{p}: NOT reorderable (single group / non-progressive)")
        if args.json:
            _emit({"summary": {"files": len(paths), "reorderable": k}})
        else:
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
        if args.json:
            _emit({"summary": {"files": 0, "reordered": 0, "copied": 0, "failed": 0,
                               "seconds": 0.0, "model_load_seconds": 0.0}})
        else:
            print(f"no .jxl files in {in_dir}")
        return 0

    t0 = time.perf_counter()
    model = _load_model(args)
    if model is None:
        return 1
    load = time.perf_counter() - t0
    try:
        results = reorder_folder(
            in_dir, out_dir, model=model, min_benefit=args.min_benefit,
            dump_dir=Path(args.dump_map) if args.dump_map else None, verbose=args.verbose,
            on_result=(lambda r: _emit(_file_json(r, out_dir))) if args.json
            else (lambda r: print(_line(r), flush=True)))
    except FolderUsageError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    failed = sum(r.error is not None for r in results)
    reordered = sum(r.status is Status.REORDERED for r in results)
    copied = len(results) - failed - reordered
    if args.json:
        _emit({"summary": {"files": len(results), "reordered": reordered, "copied": copied,
                           "failed": failed, "seconds": round(time.perf_counter() - t0, 3),
                           "model_load_seconds": round(load, 3)}})
        return 1 if failed else 0
    print(f"done: {len(results)} files — {reordered} reordered, {copied} copied, "
          f"{failed} failed ({time.perf_counter() - t0:.1f} s, model load {load:.1f} s)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
