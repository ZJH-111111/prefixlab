"""Command-line front end for built-in and local traces."""

import argparse
from pathlib import Path

from .cache import BASELINES, DEFAULT_WINDOW, POLICIES
from .experiment import DEFAULT_BUDGETS, benchmark
from .index import INDEXES
from .report import write_results
from .traces import read_trace, workloads


def positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate block-level KV prefix reuse.")
    parser.add_argument(
        "--trace", type=Path, help="Use a local JSONL trace instead of built-in prompts."
    )
    parser.add_argument(
        "--block-size", type=positive, default=16, help="Tokens per block (default 16)."
    )
    parser.add_argument(
        "--budgets",
        nargs="+",
        type=positive,
        default=DEFAULT_BUDGETS,
        help="Resident block counts (default 4 8 16 32).",
    )
    parser.add_argument(
        "--history-factor",
        type=positive,
        default=4,
        help="Two-hit history keys per resident slot (default 4).",
    )
    parser.add_argument("--adaptive", action="store_true", help="Include online policy selection.")
    parser.add_argument(
        "--index",
        choices=INDEXES,
        default="cachetools",
        help="LRU implementation for all indexes (default cachetools).",
    )
    parser.add_argument(
        "--window",
        type=positive,
        help=f"Previous requests scored by --adaptive (default {DEFAULT_WINDOW}).",
    )
    parser.add_argument(
        "--out", type=Path, help="Write summary.csv and reuse.svg to this directory."
    )
    args = parser.parse_args()
    if args.window is not None and not args.adaptive:
        parser.error("--window requires --adaptive")
    try:
        if args.trace and args.out:
            for name in ("summary.csv", "reuse.svg"):
                if args.trace.resolve() == (args.out / name).resolve():
                    raise ValueError("the output would overwrite the input trace")
        traces = {"custom": read_trace(args.trace)} if args.trace else workloads()
        rows = benchmark(
            traces,
            sorted(set(args.budgets)),
            args.block_size,
            args.history_factor,
            policies=POLICIES if args.adaptive else BASELINES,
            window=args.window or DEFAULT_WINDOW,
            index=args.index,
        )
        if args.out:
            write_results(rows, args.out)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))

    print("trace   blocks   policy      reuse   prefill_tokens   evictions   switches")
    for row in rows:
        print(
            f"{row.workload:7} {row.capacity_blocks:6}   {row.policy:8} "
            f"{row.reuse:7.2%} {row.prefill_tokens:16,} {row.evictions:11,} {row.switches:10,}"
        )


if __name__ == "__main__":
    main()
