"""Command-line interface for local reconstruction without network access."""

import argparse
import hashlib
import logging
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter

import numpy as np

from . import __version__, features, ocean, product, sources
from .config import Paths


def days(start, end=None):
    """Expand a calendar year or two ISO dates, including the final day."""
    if len(start) == 4 and start.isdigit():
        if end:
            raise ValueError("Use YYYY-MM-DD, not a whole year, with --end")
        first, last = date(int(start), 1, 1), date(int(start), 12, 31)
    else:
        first = date.fromisoformat(start)
        last = date.fromisoformat(end) if end else first
    if first > last or first.year < 2003 or last.year > 2022:
        raise ValueError("Use an ascending date range within 2003–2022")
    for offset in range((last - first).days + 1):
        yield first + timedelta(days=offset)


def reconstruct(day, paths, engine, batch_size, digest):
    """Process one date and release input arrays before loading the next."""
    a = sources.load(day, paths)
    o = ocean.load(day, paths)
    ids = features.indices(a, o)
    if not ids.size:
        raise ValueError(f"No usable ocean pixels for {day}")
    print(f"{day}: {ids.size:,} supported columns", flush=True)
    grid = np.full((len(features.DEPTHS), np.prod(product.SHAPE[1:])), product.FILL, np.float32)
    for start in range(0, len(ids), batch_size):
        idx = ids[start : start + batch_size]
        layer, bottom = features.block(a, o, day, idx)
        pred = features.predict(engine, layer, bottom)
        grid[:, idx] = np.where(np.isfinite(pred), pred, product.FILL)
    return product.save(
        product.target(day, paths),
        day,
        grid.reshape(product.SHAPE),
        o["rrs_count"],
        digest,
        a["files"] + o["files"],
    )


def parser():
    cli = argparse.ArgumentParser(prog="gdpp-cyrano", description=__doc__)
    cli.add_argument("--version", action="version", version=__version__)
    subs = cli.add_subparsers(dest="command", required=True)
    demo = subs.add_parser("demo", help="predict two synthetic water columns offline")
    pre = subs.add_parser(
        "check-inputs", help="check file paths and sample the environmental inputs"
    )
    verify = subs.add_parser("validate", help="check a daily NetCDF product")
    run = subs.add_parser("run", help="process prepared daily inputs, skipping verified dates")
    verify.add_argument("filename", type=Path)
    verify.add_argument("--date", required=True, type=date.fromisoformat)
    for p in (pre, run):
        p.add_argument("start", help="YYYY-MM-DD or YYYY")
        p.add_argument("--end", help="last date (inclusive), YYYY-MM-DD")
        p.add_argument("--config", default="config.json", type=Path)
    for p in (demo, run):
        p.add_argument("--weights", type=Path, help="custom exported model.npz")
        p.add_argument(
            "--device", choices=("auto", "cpu", "cuda"), default="cpu" if p is demo else "auto"
        )
        p.add_argument(
            "--cpu-trees", action="store_true", help="disable Windows CUDA tree acceleration"
        )
    run.add_argument(
        "--batch-size", type=int, default=32768, help="maximum pixels per inference batch"
    )
    return cli


def execute(args):
    if args.command == "validate":
        print("Valid pixels per depth:", product.check(args.filename, args.date))
        return
    if args.command != "demo":
        paths = Paths.read(args.config)
        dates = list(days(args.start, args.end))
        if args.command == "check-inputs":
            for day in dates:
                files, _ = sources.check(day, paths)
                print(f"{day}: found {len(files) + len(ocean.check(day, paths))} input files")
            return
        if args.batch_size <= 0:
            raise ValueError("--batch-size must be positive")

    import torch

    from .model import MODEL_SHA256, Engine

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    digest = (
        MODEL_SHA256
        if args.weights is None
        else hashlib.sha256(args.weights.read_bytes()).hexdigest()
    )
    with Engine(device=args.device, weights=args.weights, gpu_tree=not args.cpu_trees) as engine:
        print(f"Networks: {engine.device} | trees: {engine.tree_backend}", flush=True)
        if args.command == "demo":
            from .demo import show

            show(engine)
            return
        for day in dates:
            target = product.target(day, paths)
            if target.exists():
                product.check(target, day, model_id=digest)
                print(f"{day}: verified and skipped {target}", flush=True)
                continue
            start = perf_counter()
            print(f"{day}: loading inputs", flush=True)
            counts = reconstruct(day, paths, engine, args.batch_size, digest)
            elapsed = perf_counter() - start
            print(f"{day}: saved {target} in {elapsed:.1f} s, valid counts: {counts}", flush=True)


def main():
    cli = parser()
    args = cli.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        execute(args)
    except (ValueError, KeyError, AssertionError, OSError, RuntimeError) as exc:
        cli.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
