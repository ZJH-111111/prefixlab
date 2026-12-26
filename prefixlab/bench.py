"""Paired CPU replay of two admission policies and two LRU index implementations."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from .cache import POLICIES, PrefixCache, Prompt
from .index import INDEXES
from .study import BLOCK_SIZES, TOKEN_BUDGETS
from .traces import phases, workloads

SEED_GROUPS = (range(101, 113), range(113, 125))
BLOCKS, SIZE, WINDOW = 8, 16, 8
POLICY_PAIR = ("lru", "adaptive")
CONDITIONS = tuple((policy, index) for policy in POLICY_PAIR for index in INDEXES)
# Every condition occupies every position once in four rounds. Each pair of
# distinct conditions is adjacent in each direction once per four rounds.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def snapshot(cache: PrefixCache) -> tuple:
    """Read key sets without touching LRU recency. No work here is timed."""
    selector = cache.selector
    return (
        cache.mode,
        frozenset(cache.resident),
        frozenset(cache.history) if cache.history is not None else None,
        None
        if selector is None
        else (
            selector.balance,
            tuple(selector.deltas),
            frozenset(selector.lru),
            frozenset(selector.gated),
        ),
    )


def verify(traces: dict[str, list[Prompt]]) -> dict[str, int]:
    """Compare outputs and state after every request, failing at the first divergence."""
    totals = dict.fromkeys(POLICIES, 0)
    for policy in POLICIES:
        for size in BLOCK_SIZES:
            for budget in TOKEN_BUDGETS:
                for name, stream in traces.items():
                    old, new = (
                        PrefixCache(budget // size, size, policy, window=WINDOW, index=index)
                        for index in INDEXES
                    )
                    for position, prompt in enumerate(stream):
                        if old.access(prompt) != new.access(prompt) or snapshot(old) != snapshot(
                            new
                        ):
                            raise RuntimeError(
                                f"divergence: {policy} block={size} budget={budget} "
                                f"trace={name} request={position}"
                            )
                        totals[policy] += 1
    return totals


def _trial(streams: list[list[Prompt]], condition: int) -> tuple[int, list[int]]:
    policy, index = CONDITIONS[condition]
    caches = [PrefixCache(BLOCKS, SIZE, policy, window=WINDOW, index=index) for _ in streams]
    start = perf_counter_ns()
    reused = [
        sum(cache.access(prompt).reused for prompt in stream)
        for cache, stream in zip(caches, streams, strict=True)
    ]
    return perf_counter_ns() - start, reused


def measure(traces: dict[int, list[Prompt]], rounds: int) -> dict:
    if not traces or any(not trace for trace in traces.values()):
        raise ValueError("each timing group needs non-empty traces")
    if rounds < 4 or rounds % 4:
        raise ValueError("rounds must be a positive multiple of four")

    streams = list(traces.values())
    expected = {}
    timings = {f"{policy}_{index}": [] for policy, index in CONDITIONS}
    for trial in range(-1, rounds):
        for condition in ORDERS[trial % len(ORDERS)]:
            policy, index = CONDITIONS[condition]
            elapsed, reused = _trial(streams, condition)
            if expected.setdefault(policy, reused) != reused:
                raise RuntimeError(f"token totals differ across indexes or trials for {policy}")
            if trial >= 0:  # One untimed-for-reporting warmup per condition.
                timings[f"{policy}_{index}"].append(elapsed)

    medians = {name: median(values) / 1e6 for name, values in timings.items()}
    reductions = {
        policy: 100 * (1 - medians[f"{policy}_keys"] / medians[f"{policy}_cachetools"])
        for policy in POLICY_PAIR
    }
    return {
        "seeds": list(traces),
        "requests": sum(map(len, streams)),
        "input_tokens": sum(len(p.tokens) for stream in streams for p in stream),
        "reused_by_seed": expected,
        "reused_tokens": {policy: sum(values) for policy, values in expected.items()},
        "elapsed_ns": timings,
        "median_ms": medians,
        "median_reduction_pct": reductions,
        "adaptive_minus_lru_keys_ms": medians["adaptive_keys"] - medians["lru_keys"],
    }


def run(rounds: int) -> dict:
    groups = [{seed: phases(seed) for seed in group} for group in SEED_GROUPS]
    traces = workloads()
    for group in groups:
        traces.update({f"seed-{seed}": trace for seed, trace in group.items()})
    comparisons = verify(traces)
    return {
        "environment": {
            "system": platform.system(),
            "architecture": platform.machine(),
            "runtime": platform.python_implementation(),
            "python": platform.python_version(),
            "cachetools": version("cachetools"),
        },
        "checks_by_policy": comparisons,
        "check_block_tokens": BLOCK_SIZES,
        "check_capacity_tokens": TOKEN_BUDGETS,
        "protocol": {
            "timer": "perf_counter_ns",
            "capacity_blocks": BLOCKS,
            "block_tokens": SIZE,
            "window": WINDOW,
            "rounds": rounds,
            "warmup_rounds": 1,
            "conditions": [f"{policy}_{index}" for policy, index in CONDITIONS],
            "warmup_order": ORDERS[-1],
            "order_cycle": ORDERS,
        },
        "groups": [measure(group, rounds) for group in groups],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=12, help="Timed rounds, a multiple of four.")
    parser.add_argument(
        "--out", type=Path, default=Path("out"), help="Output directory (default out)."
    )
    args = parser.parse_args()
    if args.rounds < 4 or args.rounds % 4:
        parser.error("--rounds must be a positive multiple of four")
    report = run(args.rounds)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "index-bench.json"
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Per-request comparisons", report["checks_by_policy"])
    for group in report["groups"]:
        print(f"Seeds {group['seeds'][0]}-{group['seeds'][-1]}, {group['requests']} requests")
        for policy in POLICY_PAIR:
            ms = group["median_ms"]
            pct = group["median_reduction_pct"][policy]
            print(
                f"  {policy:8}  {ms[policy + '_cachetools']:.2f} -> {ms[policy + '_keys']:.2f} ms  "
                f"reduction {pct:.2f}%  reused {group['reused_tokens'][policy]} tokens"
            )
        print(f"  adaptive minus LRU (keys): {group['adaptive_minus_lru_keys_ms']:+.2f} ms")
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
