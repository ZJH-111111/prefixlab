"""Dependency-free CSV and SVG output for a single experiment."""

import csv
from dataclasses import asdict
from itertools import groupby
from pathlib import Path
from xml.sax.saxutils import escape

from .experiment import Result

COLORS = {"lru": "#3559B8", "two-hit": "#087B70", "adaptive": "#B34820"}
TITLES = {"scan": "Scan traffic", "pairs": "Two visits", "chat": "Growing chats"}


def chart(rows: list[Result]) -> str:
    adaptive = any(row.policy == "adaptive" for row in rows)
    caption = "LRU and two-hit admission" if not adaptive else "LRU, two-hit and adaptive admission"
    groups = [(key, list(group)) for key, group in groupby(rows, key=lambda r: r.workload)]
    height = 124 + len(groups) * 53 + len(rows) * 23 + 34
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="860" height="{height}" '
        f'viewBox="0 0 860 {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Prompt token reuse by cache budget</title>',
        f'<desc id="desc">Comparison of {caption} across workloads.</desc>',
        f'<rect width="860" height="{height}" fill="#FAFBFD" rx="12"/>',
        '<g font-family="Segoe UI, Helvetica, Arial, sans-serif">',
    ]

    def label(x, y, value, size=14, fill="#213354", weight=400, anchor="start"):
        elements.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    label(30, 38, "Prompt token reuse", 24, weight=700)
    label(30, 65, f"Serial replay   /   {rows[0].block_tokens} tokens per block", 15, "#5B677F")
    legend = [(573, "LRU", "lru"), (668, "Two-hit", "two-hit")]
    if adaptive:
        legend = [(489, "LRU", "lru"), (574, "Two-hit", "two-hit"), (691, "Adaptive", "adaptive")]
    for x, name, policy in legend:
        elements.append(f'<rect x="{x}" y="31" width="21" height="10" fill="{COLORS[policy]}"/>')
        label(x + 29, 42, name, 16, weight=600)

    start, width = 190, 566
    label(30, 103, "KV BLOCKS", 12, "#5B677F", 700)
    for pct in range(0, 101, 25):
        x = start + width * pct / 100
        label(x, 103, f"{pct}%", 13, "#5B677F", anchor="middle")

    y = 122
    for name, group in groups:
        elements.append(f'<rect x="24" y="{y}" width="812" height="29" rx="4" fill="#E8EDF5"/>')
        label(34, y + 20, TITLES.get(name, name), 15, weight=700)
        label(822, y + 20, f"{group[0].requests} prompts", 14, anchor="end")
        y += 40
        for pct in range(0, 101, 25):
            x = start + width * pct / 100
            elements.append(f'<path d="M{x} {y} v{23 * len(group) - 6}" stroke="#D1DBEB"/>')
        for row in group:
            if row.policy == "lru":
                label(44, y + (36 if adaptive else 25), row.capacity_blocks, 16, weight=600)
            color = COLORS[row.policy]
            label(174, y + 12, row.policy.upper(), 11, color, 700, "end")
            length = row.reuse * width
            elements.append(
                f'<rect x="{start}" y="{y}" width="{length:.2f}" height="15" rx="2" fill="{color}"/>'
            )
            label(f"{start + length + 8:.2f}", y + 13, f"{row.reuse:.1%}", 14, color, 600)
            y += 23
        y += 13
    label(
        30,
        height - 15,
        "Full blocks only   /   Cold start per run   /   Excludes decode",
        13,
        "#5B677F",
    )
    return "\n".join([*elements, "</g>", "</svg>", ""])


def write_csv(rows: list[Result], path: Path) -> None:
    fields = list(asdict(rows[0]))
    # Keep the original two-policy export schema for existing experiments.
    if not any(row.policy == "adaptive" for row in rows):
        fields = fields[: fields.index("shadow_keys")]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, [*fields, "reuse_ratio"], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            values = {field: getattr(row, field) for field in fields}
            writer.writerow({**values, "reuse_ratio": f"{row.reuse:.6f}"})


def write_results(rows: list[Result], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(rows, directory / "summary.csv")
    (directory / "reuse.svg").write_text(chart(rows), encoding="utf-8", newline="\n")
