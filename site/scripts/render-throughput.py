"""Render the public job 789768 throughput figure from its retained CSV."""

import csv
import math
from pathlib import Path


SITE = Path(__file__).resolve().parents[1]
DATA = SITE / "data/789768-throughput.csv"
FIGURE = SITE / "figures/789768-throughput.svg"
LEFT, RIGHT, TOP, BOTTOM = 70, 856, 62, 293


def x(update: float) -> float:
    return LEFT + (update - 0.5) * (RIGHT - LEFT) / 60


def y(rate: float) -> float:
    return BOTTOM - rate * (BOTTOM - TOP) / 2000


def main() -> None:
    """Plot all logged samples without filling the unmeasured window."""
    with DATA.open(newline="", encoding="utf-8") as file:
        rows = [
            (int(row["update"]), float(row["tokens_per_second_per_gpu"]))
            for row in csv.DictReader(file)
        ]
    if [update for update, _ in rows] != list(range(1, 27)):
        raise ValueError("expected exactly the 26 logged updates from job 789768")
    if any(not math.isfinite(rate) or not 0 < rate <= 2000 for _, rate in rows):
        raise ValueError("throughput outside the plotted range")

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 356" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">Chonk throughput per GPU on 64 MI300As</title>',
        '<desc id="desc">Updates 1–26 of job 789768. Updates 11–26 make up the '
        'reported window. The run stopped before the planned 45–60 window.</desc>',
        '<rect width="880" height="356" rx="14" fill="#fff"/>',
        '<g font-family="system-ui, sans-serif" font-size="13" fill="#344b61">',
        f'<text x="{LEFT}" y="29" font-weight="700">Tokens/s/GPU</text>',
    ]
    for first, last, color, annotation in (
        (11, 26, "#dcefeb", "11–26 · reported window"),
        (45, 60, "#f0f3f7", "45–60 · not measured"),
    ):
        start, end = x(first - 0.5), x(last + 0.5)
        svg.append(
            f'<rect x="{start:.2f}" y="{TOP}" width="{end - start:.2f}" '
            f'height="{BOTTOM - TOP}" fill="{color}"/>'
        )
        svg.append(
            f'<text x="{(start + end) / 2:.2f}" y="49" text-anchor="middle" '
            f'font-weight="600">{annotation}</text>'
        )
    for tick in (0, 500, 1000, 1500, 2000):
        height = y(tick)
        svg.extend((
            f'<line x1="{LEFT}" y1="{height:.2f}" x2="{RIGHT}" y2="{height:.2f}" stroke="#d8e1e9"/>',
            f'<text x="{LEFT - 10}" y="{height + 4:.2f}" text-anchor="end">{tick:,}</text>',
        ))
    for tick in (1, 10, 20, 30, 40, 50, 60):
        svg.append(f'<text x="{x(tick):.2f}" y="314" text-anchor="middle">{tick}</text>')
    svg.extend((
        f'<text x="{(LEFT + RIGHT) / 2:.2f}" y="339" text-anchor="middle">Training update</text>',
        f'<text x="{x(27.5):.2f}" y="{y(1200):.2f}">Run stopped after update 26</text>',
    ))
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
