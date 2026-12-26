"""Fixed protocol for three policies, seeded phase changes and window sensitivity."""

import argparse
import csv
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from .cache import DEFAULT_WINDOW, POLICIES
from .experiment import Result, benchmark
from .report import COLORS, write_csv
from .traces import phases, workloads

SEEDS = tuple(range(101, 113))
TOKEN_BUDGETS = (64, 128, 256, 512)
BLOCK_SIZES = (8, 16, 32)
CONTROL = (16, 128)
WINDOWS = (2, DEFAULT_WINDOW, 32)


@dataclass(frozen=True)
class Comparison:
    block_tokens: int
    capacity_tokens: int
    window: int
    seeds: int
    requests: int
    input_tokens: int
    lru_reused: int
    two_hit_reused: int
    adaptive_reused: int
    wins: int
    ties: int
    losses: int

    @property
    def gain_pp(self) -> float:
        """Pooled difference in percentage points against the better fixed policy."""
        baseline = max(self.lru_reused, self.two_hit_reused)
        return 100 * (self.adaptive_reused - baseline) / self.input_tokens


def sweep(seeds: tuple[int, ...] = SEEDS) -> list[Result]:
    rows = []
    for seed in seeds:
        trace = {"phases": phases(seed)}
        for size in BLOCK_SIZES:
            capacities = [budget // size for budget in TOKEN_BUDGETS]
            rows.extend(benchmark(trace, capacities, size, policies=POLICIES, seed=seed))
        size, budget = CONTROL
        for window in WINDOWS:
            if window != DEFAULT_WINDOW:
                rows.extend(
                    benchmark(
                        trace,
                        [budget // size],
                        size,
                        policies=("adaptive",),
                        window=window,
                        seed=seed,
                    )
                )
    return rows


def compare(rows: list[Result]) -> list[Comparison]:
    """Pair policies by seed before pooling tokens. Reject missing or duplicate runs."""
    seeds = {row.seed for row in rows}
    if not seeds or None in seeds:
        raise ValueError("expected seeded traces")
    groups = defaultdict(dict)
    for row in rows:
        key = row.block_tokens, row.capacity_blocks * row.block_tokens
        run = row.seed, row.policy, row.window
        if run in groups[key]:
            raise ValueError(f"duplicate run {key} {run}")
        groups[key][run] = row

    if set(groups) != {(size, budget) for size in BLOCK_SIZES for budget in TOKEN_BUDGETS}:
        raise ValueError("incomplete budget grid")
    summary = []
    for (size, budget), runs in sorted(groups.items()):
        windows = WINDOWS if (size, budget) == CONTROL else (DEFAULT_WINDOW,)
        if len(runs) != len(seeds) * (2 + len(windows)):
            raise ValueError(f"unpaired runs at {size}/{budget}")
        for window in windows:
            requests = inputs = eager = gated = adaptive = wins = ties = 0
            for seed in seeds:
                try:
                    baseline = runs[seed, "lru", 0]
                    two_hit = runs[seed, "two-hit", 0]
                    auto = runs[seed, "adaptive", window]
                except KeyError as exc:
                    raise ValueError(f"unpaired run {exc} at {size}/{budget}") from exc
                if len({(r.requests, r.input_tokens) for r in (baseline, two_hit, auto)}) != 1:
                    raise ValueError(f"mismatched inputs for seed {seed}")
                requests += auto.requests
                inputs += auto.input_tokens
                eager += baseline.reused_tokens
                gated += two_hit.reused_tokens
                adaptive += auto.reused_tokens
                best = max(baseline.reused_tokens, two_hit.reused_tokens)
                wins += auto.reused_tokens > best
                ties += auto.reused_tokens == best
            summary.append(
                Comparison(
                    size,
                    budget,
                    window,
                    len(seeds),
                    requests,
                    inputs,
                    eager,
                    gated,
                    adaptive,
                    wins,
                    ties,
                    len(seeds) - wins - ties,
                )
            )
    return summary


def chart(summary: list[Comparison]) -> str:
    cells = {(r.block_tokens, r.capacity_tokens): r for r in summary if r.window == DEFAULT_WINDOW}
    main = cells[CONTROL]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="578" '
        'viewBox="0 0 920 578" role="img" aria-labelledby="title desc">',
        '<title id="title">Prefix cache reuse on shifting traffic</title>',
        '<desc id="desc">Token reuse by policy followed by adaptive gains over the stronger '
        "fixed policy at each block size and budget.</desc>",
        '<rect width="920" height="578" rx="12" fill="#F8FAFC"/>',
        '<g font-family="Segoe UI, Helvetica, Arial, sans-serif" fill="#1A2B45">',
    ]

    def text(x, y, label, size=14, weight=400, fill="#1A2B45", anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}">{label}</text>'
        )

    text(32, 40, "Token reuse on shifting traffic", 25, 700)
    text(
        32,
        67,
        f"{main.seeds} seeds   /   {main.requests:,} prompts   /   "
        f"{main.input_tokens:,} input tokens   /   Synthetic, serial replay",
        15,
        fill="#50617B",
    )
    text(32, 106, f"{main.capacity_tokens} KV tokens, {main.block_tokens} per block", 16, 600)
    text(701, 106, "REUSED", 12, 600, "#50617B", "end")
    text(883, 106, "PREFILL TOKENS", 12, 600, "#50617B", "end")
    counts = main.lru_reused, main.two_hit_reused, main.adaptive_reused
    for i, (name, reused) in enumerate(zip(POLICIES, counts, strict=True)):
        y = 124 + 36 * i
        ratio = reused / main.input_tokens
        text(32, y + 15, name.upper(), 14, 700, COLORS[name])
        svg.append(f'<rect x="153" y="{y}" width="411" height="20" rx="2" fill="#E2E8F0"/>')
        svg.append(
            f'<rect x="153" y="{y}" width="{411 * ratio:.2f}" height="20" '
            f'rx="2" fill="{COLORS[name]}"/>'
        )
        text(701, y + 15, f"{ratio:.2%}", 16, 600, anchor="end")
        text(883, y + 15, f"{main.input_tokens - reused:,}", 16, 600, anchor="end")

    svg.append('<path d="M32 249H888" stroke="#D1DBEB"/>')
    text(32, 282, "Adaptive gain over the better fixed policy", 20, 700)
    text(
        32,
        305,
        "Pooled difference in percentage points   /   Columns hold total KV tokens fixed",
        14,
        fill="#50617B",
    )
    text(32, 342, "TOKENS / BLOCK", 12, 600, "#50617B")
    for column, budget in enumerate(TOKEN_BUDGETS):
        text(266 + column * 176, 342, f"{budget} tokens", 14, 600, anchor="middle")
    peak = max(abs(item.gain_pp) for item in cells.values()) or 1
    for i, size in enumerate(BLOCK_SIZES):
        y = 355 + 53 * i
        text(39, y + 29, size, 17, 600)
        for j, budget in enumerate(TOKEN_BUDGETS):
            gain = cells[size, budget].gain_pp
            x = 182 + 176 * j
            color = "#087B70" if gain >= 0 else "#C44522"
            opacity = 0.12 + 0.85 * abs(gain) / peak
            svg.append(
                f'<rect x="{x}" y="{y}" width="168" height="45" rx="4" '
                f'fill="{color}" fill-opacity="{opacity:.3f}"/>'
            )
            text(
                x + 84,
                y + 29,
                f"{gain:+.2f}",
                17,
                600,
                "#FFFFFF" if opacity > 0.70 else "#132D40",
                "middle",
            )
    text(
        32,
        550,
        f"Decision window: {DEFAULT_WINDOW} completed requests. "
        "Only resident KV blocks count toward reuse.",
        14,
        fill="#50617B",
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


def run(directory: Path) -> list[Comparison]:
    directory.mkdir(parents=True, exist_ok=True)
    fixed = benchmark(workloads(), policies=POLICIES)
    runs = sweep()
    summary = compare(runs)
    write_csv(fixed, directory / "fixed.csv")
    write_csv(runs, directory / "seeds.csv")
    with (directory / "sensitivity.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, [*asdict(summary[0]), "gain_pp"], lineterminator="\n")
        writer.writeheader()
        for row in summary:
            writer.writerow({**asdict(row), "gain_pp": f"{row.gain_pp:.6f}"})
    (directory / "study.svg").write_text(chart(summary), encoding="utf-8", newline="\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("out"), help="Output directory (default out)."
    )
    args = parser.parse_args()
    print("block   budget   window   gain (pp)   wins/ties/losses")
    for row in run(args.out):
        print(
            f"{row.block_tokens:5} {row.capacity_tokens:8} {row.window:8} "
            f"{row.gain_pp:+11.2f}   {row.wins}/{row.ties}/{row.losses}"
        )
