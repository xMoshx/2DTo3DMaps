"""The review pack for inferred face maps: what to open before baking and judging in the engine.

    python 2DTo3DMaps marks --all --review

Writes .2DTo3DMaps/preview/review/<folder>.png (per sheet: paint, kind, the face map on disk and the new one,
both shaded by three suns) and REVIEW.md beside them: one line per sheet with the marks painted, the change
against the map on disk, the lint, and, from review_notes.json beside it when present ({"<sheet_reader.name_of>":
{"confidence": ..., "look": ...}}), how sure the painting pass was and what to look at in the engine.
"""
import json
import os

import numpy as np
from PIL import Image, ImageDraw

import config
import shading_score
import sheet_reader

ROWS = ("paint", "kind", "side", "old normals", "new normals", "old lit", "new lit")
KIND_KEY = "kind colours: wall red, top yellow, round blue, lying cyan, flat white, stick brown, upright green, blob purple, attached pink, foot light green, dome orange"


def sheet_image(name, rows):
    """One sheet's rows stacked under its name, scaled 2x (1x past 120 px tall)."""
    scale = 1 if rows["paint"].shape[0] > 120 else 2
    parts = [rows[r] for r in ROWS if r in rows]
    body = Image.fromarray(np.concatenate(parts, axis=0), "RGB")
    body = body.resize((body.width * scale, body.height * scale), Image.NEAREST)
    out = Image.new("RGB", (max(body.width, 360), body.height + 14), (24, 24, 30))
    ImageDraw.Draw(out).text((2, 1), f"{name}: " + " / ".join(r for r in ROWS if r in rows), fill=(230, 230, 230))
    out.paste(body, (0, 14))
    return out


def write(results):
    """results: [(sheet path, part, face_maps.run() result)]."""
    out = config.cache("preview", "review")
    os.makedirs(out, exist_ok=True)
    notes_path = os.path.join(out, "review_notes.json")
    notes = json.load(open(notes_path, encoding="utf-8")) if os.path.exists(notes_path) else {}
    lines = ["# Face maps: review pack", "",
             "Open the folders' PNGs beside this file. Per sheet, top to bottom: the paint, what solved each pixel",
             f"({KIND_KEY}), the face map on disk and the new one, then each shaded by three suns (low west,",
             "overhead, low east; old above new). Change = the new map against the one on disk: largest normal turn,",
             "share of pixels that moved (> 2 deg or > 0.5 px), largest north move. Lint = errors / warnings",
             "(`python 2DTo3DMaps marks <sheet>` prints them). Score = how much of the paint's shading",
             "inside its colour ramps the solved form explains, 0..1, under the sheet's fitted light (shading_score.py;",
             "compare runs with --diff, the number alone means little across sheets).", ""]
    named = [(*os.path.split(sheet_reader.name_of(path, part)), r) for path, part, r in results]
    for folder in sorted({f for f, _, _ in named}):
        mine = [(n, r) for f, n, r in named if f == folder]
        images = [sheet_image(n, r["rows"]) for n, r in mine]
        canvas = Image.new("RGB", (max(i.width for i in images), sum(i.height + 6 for i in images)), (24, 24, 30))
        y = 0
        for img in images:
            canvas.paste(img, (0, y))
            y += img.height + 6
        file = folder.replace("/", "_") + ".png"
        canvas.save(os.path.join(out, file))
        lines += [f"## {folder} ([{file}]({file}))", "",
                  "| sheet | marks | change | lint | score | confidence | look at in Play |", "|---|---|---|---|---|---|---|"]
        for n, r in mine:
            marks = ", ".join(f"`{k}` ({v} fr)" for k, v in r["marks"].items() if v) or "none"
            c = r["change"]
            change = "new" if c is None else (f"{c[0]:.0f} deg, {c[1]:.0f}% px, {c[2]:.1f} px" if c[1] >= 0.05 else "none")
            e = sum(1 for level, _, _ in r["msgs"] if level == "E")
            w = sum(1 for level, _, _ in r["msgs"] if level == "W")
            note = notes.get(f"{folder}/{n}", {})
            score = shading_score.label(r.get("score"))
            lines.append(f"| {n} | {marks} | {change} | {e} / {w} | {score} | {note.get('confidence', '')} | {note.get('look', '')} |")
        lines.append("")
    with open(os.path.join(out, "REVIEW.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print("review ->", os.path.join(out, "REVIEW.md"))
