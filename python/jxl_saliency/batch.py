"""Folder / multi-file reordering with one already-loaded saliency model.

This is the single code path for the CLI's folder mode and the perf benchmark,
so the benchmark times exactly what users run.
"""
from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from .orchestrator import Status, UnsupportedGroupSize, reorder_by_saliency
from .saliency import SaliencyModel


class FolderUsageError(ValueError):
    """Invalid input/output directory combination (nothing was written)."""


@dataclass
class FileResult:
    path: Path
    status: Status | None          # None when `error` is set
    error: str | None
    num_groups: int
    benefit: float
    seconds: float                 # wall time for this file
    stages: dict[str, float] = field(default_factory=dict)
    note: str | None = None        # why a file was not reorderable, if known


def list_jxl(in_dir: Path) -> list[Path]:
    """`*.jxl` files (case-insensitive) directly in `in_dir`, sorted by name."""
    return sorted((p for p in Path(in_dir).iterdir()
                   if p.is_file() and p.suffix.lower() == ".jxl"), key=lambda p: p.name)


def reorder_files(paths: Sequence[Path], out_dir: Path, *, model: SaliencyModel,
                  dump_dir: Path | None = None, min_benefit: float = 0.15, top_k: int = 8,
                  verbose: bool = False,
                  on_result: Callable[[FileResult], None] | None = None) -> list[FileResult]:
    """Reorder `paths` in the given order into `out_dir` (same file names).

    Not-reorderable and no-benefit files are copied unchanged so the output
    folder is always complete; so is a file whose group grid this version
    does not support (`UnsupportedGroupSize`, reported in `note`). A file that raises is recorded as an error and
    the loop continues.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if dump_dir is not None:
        Path(dump_dir).mkdir(parents=True, exist_ok=True)

    results = []
    for p in map(Path, paths):
        out = out_dir / p.name
        stages: dict[str, float] = {}
        t0 = time.perf_counter()
        try:
            res = reorder_by_saliency(
                p, out, model=model, min_benefit=min_benefit, top_k=top_k,
                dump_map=None if dump_dir is None else Path(dump_dir) / f"{p.stem}.png",
                verbose=verbose, timings=stages)
            if res.status is Status.NOT_REORDERABLE:
                # Always (re)write: an existing file may be stale output from
                # an earlier run into the same folder.
                shutil.copyfile(p, out)
            r = FileResult(p, res.status, None, res.num_groups, res.benefit,
                           time.perf_counter() - t0, stages)
        except UnsupportedGroupSize as e:
            shutil.copyfile(p, out)
            r = FileResult(p, Status.NOT_REORDERABLE, None, 0, 0.0,
                           time.perf_counter() - t0, stages, note=str(e))
        except Exception as e:  # one bad file must not stop the folder
            r = FileResult(p, None, str(e) or type(e).__name__, 0, 0.0,
                           time.perf_counter() - t0, stages)
        results.append(r)
        if on_result is not None:
            on_result(r)
    return results


def reorder_folder(in_dir: Path, out_dir: Path, **kw) -> list[FileResult]:
    """Reorder every `*.jxl` directly in `in_dir` into `out_dir`."""
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    if not in_dir.is_dir():
        raise FolderUsageError(f"input is not a directory: {in_dir}")
    if out_dir.exists() and not out_dir.is_dir():
        raise FolderUsageError(f"output exists and is not a directory: {out_dir}")
    if out_dir.resolve() == in_dir.resolve():
        raise FolderUsageError("output directory must differ from the input directory")
    paths = list_jxl(in_dir)  # listed before anything is written
    return reorder_files(paths, out_dir, **kw)
