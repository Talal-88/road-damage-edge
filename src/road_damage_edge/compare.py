"""Compare the scores of two models."""

import json
from html import escape
from pathlib import Path

from road_damage_edge.corrupt import CORRUPTIONS, LEVELS

COLORS = ("#257de0", "#f47230")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
Y_MAX = 0.8


def load_pair(first: Path, second: Path) -> dict[str, dict]:
    """Read two score files, named after their files without the split."""
    results = [json.loads(path.read_text(encoding="utf-8")) for path in (first, second)]
    for key in ("split", "photos", "image_size"):
        if results[0][key] != results[1][key]:
            raise ValueError(f"cannot compare, {key} differs: {results[0][key]}, {results[1][key]}")
    if results[0]["scores"].keys() != results[1]["scores"].keys():
        raise ValueError("cannot compare, the files cover different conditions")
    names = [path.stem.removesuffix(f"_{results[0]['split']}") for path in (first, second)]
    if names[0] == names[1]:
        raise ValueError(f"both files are called {names[0]}")
    return dict(zip(names, results, strict=True))


def table(pair: dict[str, dict]) -> str:
    """Markdown table of mAP50 for every condition."""
    first, second = pair
    lines = [
        f"| Photos | {first} | {second} | Change |",
        "|---|---|---|---|",
    ]
    for condition in pair[first]["scores"]:
        a, b = (pair[name]["scores"][condition]["map50"] for name in pair)
        label = condition.replace("_", " ")
        lines.append(f"| {label} | {a:.3f} | {b:.3f} | {round(b - a, 3) + 0.0:+.3f} |")
    return "\n".join(lines)


def chart(pair: dict[str, dict]) -> str:
    """SVG with one panel per corruption, from clean photos to the strongest level."""
    width, height, top, bottom = 900, 340, 92, 272
    panel, gap, left = 236, 54, 48

    def y(score: float) -> float:
        return bottom - score / Y_MAX * (bottom - top)

    def text(x, y, content, color=MUTED, size=13, anchor="middle", weight=400) -> str:
        return (
            f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(content)}</text>'
        )

    split = next(iter(pair.values()))["split"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
        'font-family="system-ui, Segoe UI, Arial, sans-serif">',
        f"<title>mAP50 of {escape(' and '.join(pair))} on the {split} photos</title>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        text(left, 26, f"mAP50 on the {split} photos, higher is better", INK, 15, "start", 600),
    ]
    for index, name in enumerate(pair):
        x = left + index * 120
        parts.append(f'<circle cx="{x + 5}" cy="48" r="5" fill="{COLORS[index]}"/>')
        parts.append(text(x + 16, 53, name, INK, anchor="start"))

    for number, kind in enumerate(CORRUPTIONS):
        start = left + number * (panel + gap)
        steps = [start + 14 + i * (panel - 50) / len(LEVELS) for i in range(len(LEVELS) + 1)]
        parts.append(text(start, 80, kind.replace("_", " ").capitalize(), INK, 14, "start", 600))
        for tick in (0, 0.2, 0.4, 0.6, 0.8):
            parts.append(
                f'<line x1="{start}" x2="{start + panel - 26}" y1="{y(tick):.1f}" '
                f'y2="{y(tick):.1f}" stroke="{GRID}"/>'
            )
            if number == 0:
                parts.append(text(start - 8, y(tick) + 4, f"{tick:.1f}", anchor="end"))
        for x, label in zip(steps, ["clean", *map(str, LEVELS)], strict=True):
            parts.append(text(x, bottom + 20, label))
        for index, result in enumerate(pair.values()):
            conditions = ["clean", *(f"{kind}_{level}" for level in LEVELS)]
            scores = [result["scores"][condition]["map50"] for condition in conditions]
            points = [(x, y(score)) for x, score in zip(steps, scores, strict=True)]
            path = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
            parts.append(
                f'<polyline points="{path}" fill="none" stroke="{COLORS[index]}" stroke-width="2"/>'
            )
            parts += [
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{COLORS[index]}" '
                'stroke="#ffffff" stroke-width="2"/>'
                for px, py in points
            ]
            parts.append(
                text(points[-1][0] + 10, points[-1][1] + 4, f"{scores[-1]:.2f}", INK, 13, "start")
            )
    parts.append(text(left, height - 18, "Level of blur, glare or darkness", anchor="start"))
    return "\n".join([*parts, "</svg>"]) + "\n"
