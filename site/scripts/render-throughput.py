"""Render the public job 789768 throughput figure from its retained CSV."""

import csv
import math
from pathlib import Path


SITE = Path(__file__).resolve().parents[1]
DATA = SITE / "data/789768-throughput.csv"
FIGURE = SITE / "figures/789768-throughput.svg"
LEFT, RIGHT, TOP, BOTTOM = 70, 856, 62, 293
LAST_UPDATE = 26


def x(update: float) -> float:
    return LEFT + (update - 0.5) * (RIGHT - LEFT) / LAST_UPDATE


def y(rate: float) -> float:
    return BOTTOM - rate * (BOTTOM - TOP) / 2000


def main() -> None:
    """Plot the 26 logged samples and highlight the reported window."""
    with DATA.open(newline="", encoding="utf-8") as file:
        rows = [
            (int(row["update"]), float(row["tokens_per_second_per_gpu"]))
            for row in csv.DictReader(file)
        ]
    if [update for update, _ in rows] != list(range(1, LAST_UPDATE + 1)):
        raise ValueError("expected exactly the 26 logged updates from job 789768")
    if any(not math.isfinite(rate) or not 0 < rate <= 2000 for _, rate in rows):
        raise ValueError("throughput outside the plotted range")

    start, end = x(10.5), x(LAST_UPDATE + 0.5)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 356" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">Chonk throughput per GPU on 64 MI300As</title>',
        '<desc id="desc">All 26 updates of job 789768. Updates 11–26 make up the reported window.</desc>',
        '<rect width="880" height="356" rx="14" fill="#fff"/>',
        '<g font-family="system-ui, sans-serif" font-size="13" fill="#344b61">',
        f'<text x="{LEFT}" y="29" font-weight="700">Tokens/s/GPU</text>',
        f'<rect x="{start:.2f}" y="{TOP}" width="{end - start:.2f}" '
        f'height="{BOTTOM - TOP}" fill="#dcefeb"/>',
        f'<text x="{(start + end) / 2:.2f}" y="49" text-anchor="middle" '
        'font-weight="600">11–26 · reported window</text>',
    ]
    for tick in (0, 500, 1000, 1500, 2000):
        height = y(tick)
        svg.extend((
            f'<line x1="{LEFT}" y1="{height:.2f}" x2="{RIGHT}" y2="{height:.2f}" stroke="#d8e1e9"/>',
            f'<text x="{LEFT - 10}" y="{height + 4:.2f}" text-anchor="end">{tick:,}</text>',
        ))
    for tick in (1, 5, 10, 15, 20, LAST_UPDATE):
        svg.append(f'<text x="{x(tick):.2f}" y="314" text-anchor="middle">{tick}</text>')
    svg.append(f'<text x="{(LEFT + RIGHT) / 2:.2f}" y="339" text-anchor="middle">Training update</text>')
    points = " ".join(f"{x(update):.2f},{y(rate):.2f}" for update, rate in rows)
    svg.append(f'<polyline points="{points}" fill="none" stroke="#00645d" stroke-width="2.5"/>')
    for update, rate in rows:
        svg.append(f'<circle cx="{x(update):.2f}" cy="{y(rate):.2f}" r="3" fill="#00645d"/>')
    svg.extend(("</g>", "</svg>", ""))

    FIGURE.parent.mkdir(exist_ok=True)
    contents = "\n".join(svg)
    if not FIGURE.is_file() or FIGURE.read_text(encoding="utf-8") != contents:
        FIGURE.write_text(contents, encoding="utf-8")


if __name__ == "__main__":
    main()
