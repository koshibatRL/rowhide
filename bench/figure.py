"""Draws the figure of the README from the measured times.

python3 bench/figure.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
DATA = HERE / "MiniCPM5-15B-A2.5B-Q4_K_M.json"
OUT = HERE.parent / "docs"
FONT = '-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans",Helvetica,Arial,sans-serif'
COLORS = {  # text, less important text, llama.cpp, Rowhide
    "light": ("#1f2328", "#59636e", "#9aa4af", "#0969da"),
    "dark": ("#f0f6fc", "#9198a1", "#656c76", "#4493f8"),
}
TITLES = {
    1.0: "All experts in memory",
    0.5: "Half in memory, half on the SSD",
    0.25: "A quarter in memory, the rest on the SSD",
}
COLUMNS, LINES, TILE, STEP = 20, 2, 11, 14  # of the squares that stand for the experts
BAR = 20


class Row(NamedTuple):
    share: float
    gigabytes: float
    speeds: dict[str, float]  # tokens per second


def rows() -> list[Row]:
    found = []
    for share, answers in json.loads(DATA.read_text())["shares"].items():
        speeds = {}
        for name in ("llama.cpp", "rowhide"):
            times = [a["ms"] for a in answers if a["program"] == name]
            speeds[name] = 1e3 * len(times) / sum(times)
        memory = max(a["memory"] for a in answers if "memory" in a)
        found.append(Row(float(share), memory / 1e9, speeds))
    return found


def text(x: float, y: float, what: str, kind: str = "", end: bool = False) -> str:
    anchor = ' text-anchor="end"' if end else ""
    return f'<text x="{x:g}" y="{y:g}" class="{kind}"{anchor}>{what}</text>'


def square(x: float, y: float, in_memory: bool) -> str:
    kind = "in" if in_memory else "out"
    return (
        f'<rect x="{x + 0.5:g}" y="{y + 0.5:g}" width="{TILE}" height="{TILE}" rx="2"'
        f' class="{kind}"/>'
    )


def squares(x: float, y: float, share: float) -> str:
    all_of_them, there = COLUMNS * LINES, round(share * COLUMNS * LINES)
    places = [divmod(i, LINES) for i in range(all_of_them)]
    return "".join(
        square(x + column * STEP, y + line * STEP, i < there)
        for i, (column, line) in enumerate(places)
    )


def bars(x: float, y: float, row: Row, longest: float, scale: float) -> str:
    parts = []
    for i, (name, label) in enumerate((("llama.cpp", "llama.cpp"), ("rowhide", "Rowhide"))):
        top, speed = y + i * (BAR + 4), row.speeds[name]
        width = longest * speed / scale
        kind = "b" if name == "rowhide" else ""
        parts += [
            text(x, top + 15, label, kind),
            f'<rect x="{x + 74:g}" y="{top:g}" width="{width:.1f}" height="{BAR}" rx="2"'
            f' class="{"r" if name == "rowhide" else "l"}"/>',
            text(x + 82 + width, top + 15, f"{speed:.1f}", kind),
        ]
    return "".join(parts)


def figure(theme: str, narrow: bool) -> str:
    ink, dim, gray, blue = COLORS[theme]
    all_rows = rows()
    scale = max(max(row.speeds.values()) for row in all_rows)
    width, step = (360, 158) if narrow else (830, 96)
    first = 98 if narrow else 66
    parts = [text(0, 16, "Tokens per second while writing an answer", "b")]
    about = "MiniCPM5-15B-A2.5B, a 9.1 GB file, on a MacBook Pro with M2 Pro"
    if narrow:
        parts += [
            text(0, 36, about.split(", on")[0], "dim"),
            text(0, 54, "MacBook Pro, M2 Pro", "dim"),
        ]
    else:
        parts.append(text(0, 36, about, "dim"))
    left, line = (0, 76) if narrow else (width - 252, 36)  # the key of the squares
    parts.append(text(left, line, "Experts:", "dim"))
    for x, there, what in ((left + 60, True, "in memory"), (left + 152, False, "on the SSD")):
        parts += [square(x, line - 11, there), text(x + 16, line, what, "dim")]
    for i, row in enumerate(all_rows):
        y = first + i * step
        times = f"{row.speeds['rowhide'] / row.speeds['llama.cpp']:.1f}×"
        parts += [
            f'<path d="M0 {y - 10.5:g}H{width}" class="rule"/>',
            text(0, y + 15, TITLES[row.share], "b"),
            squares(0, y + (45 if narrow else 46), row.share),
            text(0, y + 35, f"Rowhide uses {row.gigabytes:.1f} GB", "dim"),
            text(width, y + (62 if narrow else 48), times, "times", end=True),
            bars(0, y + 86, row, 200, scale) if narrow else bars(330, y + 18, row, 320, scale),
        ]
    height = first + len(all_rows) * step - (12 if narrow else 14)
    style = (
        f"text{{font:14px {FONT};fill:{ink}}}text.b{{font-weight:600}}text.dim{{fill:{dim}}}"
        f"text.times{{font-size:22px;font-weight:600}}.in{{fill:{dim}}}"
        f".out{{fill:none;stroke:{dim};stroke-opacity:.55}}.l{{fill:{gray}}}.r{{fill:{blue}}}"
        f".rule{{stroke:{dim};stroke-opacity:.25}}"
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}"'
        f' height="{height}"><style>{style}</style>{"".join(parts)}</svg>\n'
    )


def main() -> None:
    for theme in COLORS:
        for narrow in (False, True):
            name = f"speed-{theme}{'-narrow' if narrow else ''}.svg"
            (OUT / name).write_text(figure(theme, narrow))
            print(OUT / name)
    for row in rows():
        print(row)


if __name__ == "__main__":
    main()
