"""Generate held-out Top-1 Recall vs. label-noise chart from saved Part 6 results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

HELDOUT_RESULTS_PATH = Path("results/part6_heldout_results.json")
CHART_OUTPUT_PATH = Path("docs/images/top1_vs_noise.png")

NOISE_LEVEL_KEYS: tuple[str, ...] = ("0.00", "0.05", "0.10", "0.15", "0.20", "0.30")

METHOD_SERIES: tuple[dict[str, Any], ...] = (
    {
        "key": "soft_care_frozen",
        "label": "Soft-CARE (blend=0.25)",
        "color": "#0F766E",
        "dash": None,
        "width": 7,
    },
    {
        "key": "care_blend_0",
        "label": "CARE (blend=0)",
        "color": "#2563EB",
        "dash": None,
        "width": 6,
    },
    {
        "key": "plain_sbfl",
        "label": "Plain SBFL",
        "color": "#D97706",
        "dash": (18, 12),
        "width": 5,
    },
    {
        "key": "severity_only",
        "label": "Severity only (blend=1, ignores labels)",
        "color": "#64748B",
        "dash": (8, 10),
        "width": 5,
    },
)


def _load_font(size_px: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load clean sans-serif system font for crisp 2x supersampled rendering."""
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for font_path in candidates:
        if Path(font_path).is_file():
            return ImageFont.truetype(font_path, size=size_px)
    return ImageFont.load_default()


def _draw_dashed_segment(
    draw: ImageDraw.ImageDraw,
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    color: str,
    width: int,
    dash_pattern: tuple[int, int] | None,
) -> None:
    """Draw solid or dashed line segment cleanly between two canvas coordinates."""
    if dash_pattern is None:
        draw.line([start_xy, end_xy], fill=color, width=width)
        return

    dash_len, gap_len = dash_pattern
    dx = end_xy[0] - start_xy[0]
    dy = end_xy[1] - start_xy[1]
    seg_length = (dx * dx + dy * dy) ** 0.5
    if seg_length <= 0.0:
        return
    ux, uy = dx / seg_length, dy / seg_length
    cursor = 0.0
    while cursor < seg_length:
        seg_end = min(cursor + dash_len, seg_length)
        p0 = (start_xy[0] + ux * cursor, start_xy[1] + uy * cursor)
        p1 = (start_xy[0] + ux * seg_end, start_xy[1] + uy * seg_end)
        draw.line([p0, p1], fill=color, width=width)
        cursor += dash_len + gap_len


def _extract_holm_care_flags(heldout_results: dict[str, Any]) -> dict[str, bool]:
    """Identify noise levels where Soft-CARE vs CARE R@1 is Holm-significant (p < 0.05)."""
    flags: dict[str, bool] = {}
    paired_rows = heldout_results["single_root_main"]["paired_tests_12_holm"]["r1"]
    for row in paired_rows:
        if row["baseline"] == "care_blend_0":
            noise_key = str(row["noise_rate"])
            flags[noise_key] = float(row["holm_p_value"]) < 0.05
    return flags


def render_top1_noise_chart(
    heldout_results_path: Path = HELDOUT_RESULTS_PATH,
    output_path: Path = CHART_OUTPUT_PATH,
) -> Path:
    """Render Single-Root R@1 across noise levels to a 1200x680 anti-aliased PNG."""
    heldout_results = json.loads(heldout_results_path.read_text(encoding="utf-8"))
    by_noise = heldout_results["single_root_main"]["by_noise"]
    holm_vs_care = _extract_holm_care_flags(heldout_results)

    # Render at 2x canvas dimensions and downsample with LANCZOS for sharp typography and curves.
    width_px, height_px = 2400, 1360
    canvas = Image.new("RGB", (width_px, height_px), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)

    font_title = _load_font(46, bold=True)
    font_subtitle = _load_font(28, bold=False)
    font_axis = _load_font(28, bold=False)
    font_axis_title = _load_font(30, bold=True)
    font_legend = _load_font(26, bold=False)
    font_note = _load_font(24, bold=False)

    plot_left, plot_top = 210, 210
    plot_right, plot_bottom = 2270, 1020
    plot_width = plot_right - plot_left
    plot_height = plot_bottom - plot_top

    draw.text(
        (plot_left, 56),
        "Single-Root Top-1 Recall vs. Synthetic Label Noise (132 Held-Out Cases)",
        fill="#0F172A",
        font=font_title,
    )
    draw.text(
        (plot_left, 118),
        "5-seed averages using dataset_label flips; * marks Holm-significant Soft-CARE vs. CARE difference (30%, Holm p = 0.00030)",
        fill="#475569",
        font=font_subtitle,
    )

    # Horizontal percentage grid lines and y-axis labels.
    for pct in (0, 20, 40, 60, 80, 100):
        y_coord = plot_bottom - (pct / 100.0) * plot_height
        line_color = "#CBD5E1" if pct == 0 else "#E2E8F0"
        draw.line([(plot_left, y_coord), (plot_right, y_coord)], fill=line_color, width=3)
        label_str = f"{pct}%"
        bbox = draw.textbbox((0, 0), label_str, font=font_axis)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        draw.text((plot_left - text_w - 24, y_coord - text_h / 2 - 4), label_str, fill="#334155", font=font_axis)

    draw.line([(plot_left, plot_top), (plot_left, plot_bottom)], fill="#94A3B8", width=4)
    draw.line([(plot_left, plot_bottom), (plot_right, plot_bottom)], fill="#94A3B8", width=4)

    def x_for_noise(noise_frac: float) -> float:
        return plot_left + (noise_frac / 0.30) * plot_width

    def y_for_recall(recall_val: float) -> float:
        return plot_bottom - recall_val * plot_height

    # Vertical ticks placed proportionally by numerical noise fraction.
    for noise_key in NOISE_LEVEL_KEYS:
        noise_frac = float(noise_key)
        x_coord = x_for_noise(noise_frac)
        draw.line([(x_coord, plot_top), (x_coord, plot_bottom)], fill="#F1F5F9", width=2)
        draw.line([(x_coord, plot_bottom), (x_coord, plot_bottom + 14)], fill="#64748B", width=3)
        tick_label = f"{int(round(noise_frac * 100))}%"
        bbox = draw.textbbox((0, 0), tick_label, font=font_axis)
        text_w = bbox[2] - bbox[0]
        draw.text((x_coord - text_w / 2, plot_bottom + 24), tick_label, fill="#334155", font=font_axis)

    x_title = "Added label noise (% of trace labels flipped)"
    xt_bbox = draw.textbbox((0, 0), x_title, font=font_axis_title)
    draw.text(
        ((plot_left + plot_right) / 2 - (xt_bbox[2] - xt_bbox[0]) / 2, plot_bottom + 78),
        x_title,
        fill="#0F172A",
        font=font_axis_title,
    )
    draw.text((48, plot_top - 48), "Top-1 Recall", fill="#0F172A", font=font_axis_title)

    # Plot curves in reverse priority so Soft-CARE markers stay cleanly visible on overlaps.
    for series in reversed(METHOD_SERIES):
        method_key = series["key"]
        points: list[tuple[float, float, str, float]] = []
        for noise_key in NOISE_LEVEL_KEYS:
            recall_mean = float(by_noise[noise_key][method_key]["r1"]["mean"])
            points.append((x_for_noise(float(noise_key)), y_for_recall(recall_mean), noise_key, recall_mean))

        for idx in range(len(points) - 1):
            _draw_dashed_segment(
                draw,
                (points[idx][0], points[idx][1]),
                (points[idx + 1][0], points[idx + 1][1]),
                color=series["color"],
                width=series["width"],
                dash_pattern=series["dash"],
            )

        for px, py, noise_key, recall_mean in points:
            radius = 12 if method_key == "soft_care_frozen" else 10
            draw.ellipse(
                [(px - radius, py - radius), (px + radius, py + radius)],
                fill=series["color"],
                outline="#FFFFFF",
                width=3,
            )
            if method_key == "soft_care_frozen" and holm_vs_care.get(noise_key, False):
                callout = f"*{recall_mean * 100:.1f}% vs {float(by_noise[noise_key]['care_blend_0']['r1']['mean']) * 100:.1f}%"
                c_bbox = draw.textbbox((0, 0), callout, font=font_note)
                text_w = c_bbox[2] - c_bbox[0]
                text_h = c_bbox[3] - c_bbox[1]
                tx = plot_right - text_w - 10
                ty = py - text_h - 82
                draw.rectangle([(tx - 6, ty - 4), (tx + text_w + 6, ty + text_h + 6)], fill="#FFFFFF")
                draw.text((tx, ty), callout, fill="#0F766E", font=font_note)

    # Clean two-row legend underneath the x-axis title with zero overlap.
    legend_top = 1175
    col_positions = (plot_left, plot_left + 1020)
    for idx, series in enumerate(METHOD_SERIES):
        col_x = col_positions[idx % 2]
        row_y = legend_top + (idx // 2) * 64
        _draw_dashed_segment(
            draw,
            (col_x, row_y + 18),
            (col_x + 74, row_y + 18),
            color=series["color"],
            width=series["width"],
            dash_pattern=series["dash"],
        )
        draw.ellipse(
            [(col_x + 28, row_y + 9), (col_x + 46, row_y + 27)],
            fill=series["color"],
            outline="#FFFFFF",
            width=2,
        )
        draw.text((col_x + 94, row_y), series["label"], fill="#0F172A", font=font_legend)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    downsampled = canvas.resize((width_px // 2, height_px // 2), resample=Image.Resampling.LANCZOS)
    downsampled.save(output_path, format="PNG")
    return output_path


def main() -> None:
    """Generate the Part 6 Top-1 Recall vs. noise chart from held-out JSON results."""
    saved = render_top1_noise_chart()
    print(f"Saved chart to {saved}", flush=True)


if __name__ == "__main__":
    main()
