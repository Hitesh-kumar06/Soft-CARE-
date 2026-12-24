"""Render blend-vs-noise/detector heatmaps from descriptive tuning study JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Load Arial/DejaVu if installed, falling back to Pillow's built-in font."""
    candidates = (
        ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _color_for_r1(value: float) -> tuple[int, int, int]:
    """Interpolate a calm light-to-teal gradient for Top-1 recall in [0, 1]."""
    clamped = max(0.0, min(1.0, float(value)))
    # Low (#F8FAFC) -> Mid (#99F6E4) -> High (#0F766E)
    if clamped <= 0.5:
        t = clamped / 0.5
        r = int(248 + t * (153 - 248))
        g = int(250 + t * (246 - 250))
        b = int(252 + t * (228 - 252))
    else:
        t = (clamped - 0.5) / 0.5
        r = int(153 + t * (15 - 153))
        g = int(246 + t * (118 - 246))
        b = int(228 + t * (110 - 228))
    return (r, g, b)


def _draw_heatmap_panel(
    draw: ImageDraw.ImageDraw,
    origin_x: int,
    origin_y: int,
    title: str,
    blends: list[str],
    conditions: list[str],
    by_blend: dict[str, Any],
    font_title: ImageFont.ImageFont,
    font_label: ImageFont.ImageFont,
    font_cell: ImageFont.ImageFont,
) -> None:
    """Draw one blend x condition heatmap panel with strict beat-both outlines."""
    draw.text((origin_x, origin_y), title, fill=(15, 23, 42), font=font_title)
    top = origin_y + 62
    left = origin_x + 115
    cell_w = 135
    cell_h = 54

    cond_labels = {
        "noise_0.00": "0% noise",
        "noise_0.05": "5% noise",
        "noise_0.10": "10% noise",
        "noise_0.15": "15% noise",
        "noise_0.20": "20% noise",
        "noise_0.30": "30% noise",
        "paper": "Real paper",
        "authors": "Real authors",
        "diagnostic_lat_http": "lat+http",
    }

    for col_idx, cond in enumerate(conditions):
        cx = left + col_idx * cell_w + cell_w // 2
        draw.text((cx, top - 16), cond_labels.get(cond, cond), fill=(51, 65, 85), font=font_label, anchor="mm")

    for row_idx, b_key in enumerate(blends):
        ry = top + row_idx * cell_h
        row_lbl = f"b={b_key}"
        if b_key == "0.00":
            row_lbl = "b=0 (CARE)"
        elif b_key == "1.00":
            row_lbl = "b=1 (SevOnly)"
        draw.text((left - 10, ry + cell_h // 2), row_lbl, fill=(30, 41, 59), font=font_label, anchor="rm")

        for col_idx, cond in enumerate(conditions):
            rx = left + col_idx * cell_w
            cell = by_blend[b_key][cond]
            r1_mean = float(cell["sr_r1"]["mean"])
            mar_mean = float(cell["sr_mar"]["mean"])
            fill_rgb = _color_for_r1(r1_mean)
            draw.rectangle([rx + 2, ry + 2, rx + cell_w - 2, ry + cell_h - 2], fill=fill_rgb, outline=(203, 213, 225), width=1)

            bb = cell.get("beat_both", {})
            if bb.get("beats_both_r1"):
                draw.rectangle([rx + 3, ry + 3, rx + cell_w - 3, ry + cell_h - 3], outline=(180, 83, 9), width=4)
            elif bb.get("raw_beats_both_r1"):
                draw.rectangle([rx + 3, ry + 3, rx + cell_w - 3, ry + cell_h - 3], outline=(217, 119, 6), width=2)

            txt_rgb = (255, 255, 255) if r1_mean >= 0.65 else (15, 23, 42)
            draw.text((rx + cell_w // 2, ry + 18), f"{100*r1_mean:.1f}%", fill=txt_rgb, font=font_cell, anchor="mm")
            draw.text((rx + cell_w // 2, ry + 38), f"MAR {mar_mean:.2f}", fill=txt_rgb, font=font_label, anchor="mm")


def render_heatmap_png(results: dict[str, Any], out_path: Path) -> Path:
    """Render both paper (m=3.5,s=2.0) and authors (m=3.5,s=2.0) heatmaps into one PNG."""
    blends = [f"{float(b):.2f}" for b in results["protocol"]["blend_values"]]
    paper_grp = results["paper_main_grid"]
    auth_grp = results["authors_v1_comparison"]
    max_cols = max(len(paper_grp["conditions"]), len(auth_grp["conditions"]))

    width = max(1450, 220 + max_cols * 140)
    height = 1140
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    font_h1 = _load_font(26, bold=True)
    font_sub = _load_font(16, bold=False)
    font_title = _load_font(20, bold=True)
    font_label = _load_font(14, bold=False)
    font_cell = _load_font(17, bold=True)

    draw.text(
        (50, 28),
        "Descriptive Tuning Study (60 Tuning Cases, 5 Seeds): Blend vs. Noise & Detector Top-1 / MAR",
        fill=(15, 23, 42),
        font=font_h1,
    )
    draw.text(
        (50, 62),
        "Orange thick = strict beat-both (exceeds CARE & SevOnly with paired 95% CI > 0 or >= +5 pp); thin orange = raw beat-both only. Held-out untouched; v1 primary.",
        fill=(71, 85, 105),
        font=font_sub,
    )

    _draw_heatmap_panel(
        draw,
        50,
        105,
        "1. Paper Profile (as currently implemented, before archived Stage 1 check) — m=3.5, s=2.0 Anchor",
        blends,
        paper_grp["conditions"],
        paper_grp["by_midpoint_steepness"]["m3.5_s2.0"]["by_blend"],
        font_title,
        font_label,
        font_cell,
    )
    _draw_heatmap_panel(
        draw,
        50,
        615,
        "2. Authors Profile (optimistic v1 comparison slice) — m=3.5, s=2.0",
        blends,
        auth_grp["conditions"],
        auth_grp["by_midpoint_steepness"]["m3.5_s2.0"]["by_blend"],
        font_title,
        font_label,
        font_cell,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def main() -> None:
    """Load results JSON and write PNG heatmap."""
    parser = argparse.ArgumentParser(description="Plot blend vs noise heatmap for tuning study.")
    parser.add_argument("--in-json", type=Path, default=Path("results/tuning_blend_study_results.json"))
    parser.add_argument("--out-png", type=Path, default=Path("docs/images/tuning_blend_noise_heatmap.png"))
    args = parser.parse_args()
    results = json.loads(args.in_json.read_text(encoding="utf-8"))
    out = render_heatmap_png(results, args.out_png)
    print(f"Saved heatmap to {out}")


if __name__ == "__main__":
    main()
