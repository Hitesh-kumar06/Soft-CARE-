"""Read-only data loaders, layout builders, and chart data helpers for Part 7 dashboard."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
import json
import math
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

METHOD_DISPLAY_NAMES = {
    "plain_sbfl": "Plain SBFL",
    "care_blend_0": "CARE",
    "soft_care_frozen": "Soft-CARE",
    "severity_only": "Severity only",
    "ablation_severity_once": "Severity-once ablation",
}


def format_rank_change(care_rank: int | None, soft_rank: int | None) -> str:
    """Format rank change from CARE to Soft-CARE in plain words and arrows."""
    if care_rank is None or soft_rank is None:
        return "unranked"
    step_delta = care_rank - soft_rank
    if step_delta > 0:
        return f"↑ up {step_delta}"
    if step_delta < 0:
        return f"↓ down {abs(step_delta)}"
    return "— same"


def compute_top_k_agreement(
    care_ranking: Sequence[dict[str, Any]],
    soft_ranking: Sequence[dict[str, Any]],
    cutoff: int = 3,
) -> dict[str, Any]:
    """Summarize overlap and top-1 agreement between CARE and Soft-CARE suspects."""
    care_top = [str(row["service"]) for row in care_ranking[:cutoff]]
    soft_top = [str(row["service"]) for row in soft_ranking[:cutoff]]
    overlap_services = [svc for svc in soft_top if svc in set(care_top)]
    top1_matches = bool(care_top and soft_top and care_top[0] == soft_top[0])
    overlap_count = len(overlap_services)

    if not care_top or not soft_top:
        summary = "No ranked suspects available for this condition."
    elif top1_matches and overlap_count == min(len(care_top), len(soft_top)):
        summary = f"Both methods agree strongly: same #1 suspect and all top {len(overlap_services)} match."
    elif top1_matches:
        summary = f"Both methods share the same #1 suspect ({overlap_count} of top {cutoff} overlap)."
    elif overlap_count > 0:
        summary = f"Their #1 suspects differ, though {overlap_count} of top {cutoff} overlap."
    else:
        summary = f"Their top {cutoff} suspects do not overlap under this setting."

    return {
        "care_top": care_top,
        "soft_top": soft_top,
        "top1_matches": top1_matches,
        "overlap_count": overlap_count,
        "overlap_services": overlap_services,
        "summary": summary,
    }


def load_dashboard_index(dashboard_dir: Path) -> dict[str, Any]:
    """Load anonymous incident index JSON."""
    return json.loads((dashboard_dir / "incident_index.json").read_text(encoding="utf-8"))


def load_incident_payload(dashboard_dir: Path, incident_id: str) -> dict[str, Any]:
    """Load precomputed blind incident payload JSON for one anonymous incident ID."""
    return json.loads((dashboard_dir / "incidents" / f"{incident_id}.json").read_text(encoding="utf-8"))


def load_reveal_secret(dashboard_dir: Path, incident_id: str) -> dict[str, Any]:
    """Load true root-cause and raw case metadata only upon explicit user Reveal."""
    secrets = json.loads((dashboard_dir / "reveal_secrets.json").read_text(encoding="utf-8"))
    return dict(secrets[incident_id])


def load_heldout_results(results_path: Path) -> dict[str, Any]:
    """Load aggregate Part 6 held-out evaluation JSON."""
    return json.loads(results_path.read_text(encoding="utf-8"))


def _short_service_label(service_name: str) -> str:
    """Shorten repetitive TrainTicket prefix/suffix for readable map labels."""
    label = service_name
    if label.startswith("ts-") and label.endswith("-service"):
        label = label[3:-8]
    elif label.startswith("ts-"):
        label = label[3:]
    elif label == "istio-ingressgateway":
        label = "ingress"
    return label


def select_focused_graph_elements(
    nodes: Sequence[dict[str, Any]],
    edges: Sequence[dict[str, Any]],
    focus_roots: set[str],
    show_all: bool = False,
    top_n_suspects: int = 5,
    max_edges: int = 12,
    active_method: str = "soft_care",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Show only top suspects and their strongest connecting links unless show_all=True."""
    if show_all:
        return list(nodes), list(edges)

    rank_field = "soft_rank" if active_method == "soft_care" else "care_rank"
    weight_field = "soft_abn_weight" if active_method == "soft_care" else "care_abn_weight"

    ordered_nodes = sorted(
        nodes,
        key=lambda item: (
            item.get(rank_field) if item.get(rank_field) is not None else 10_000,
            str(item["service"]),
        ),
    )
    suspect_set = {str(item["service"]) for item in ordered_nodes[:top_n_suspects]}
    suspect_set |= set(focus_roots)

    # Keep edges between the top suspects first, sorted by abnormal call strength.
    internal_edges = [
        edge
        for edge in edges
        if str(edge["source"]) in suspect_set and str(edge["target"]) in suspect_set
    ]
    internal_edges.sort(
        key=lambda edge: (
            -float(edge.get(weight_field, 0.0)),
            -int(edge.get("raw_calls", 0)),
            str(edge["source"]),
            str(edge["target"]),
        )
    )
    selected_edges = internal_edges[:max_edges]

    # Add at most one strongest adjacent link for any top suspect left disconnected.
    connected_services = {
        str(edge["source"]) for edge in selected_edges
    } | {str(edge["target"]) for edge in selected_edges}
    extra_neighbors: set[str] = set()
    for svc in sorted(suspect_set):
        if svc in connected_services:
            continue
        incident_edges = [
            edge for edge in edges if str(edge["source"]) == svc or str(edge["target"]) == svc
        ]
        if incident_edges:
            strongest = max(
                incident_edges,
                key=lambda edge: (float(edge.get(weight_field, 0.0)), int(edge.get("raw_calls", 0))),
            )
            selected_edges.append(strongest)
            extra_neighbors.add(str(strongest["source"]))
            extra_neighbors.add(str(strongest["target"]))

    selected_names = suspect_set | extra_neighbors
    filtered_nodes = [row for row in nodes if str(row["service"]) in selected_names]
    return filtered_nodes, selected_edges


def build_service_map_svg(
    nodes: Sequence[dict[str, Any]],
    edges: Sequence[dict[str, Any]],
    active_method: str,
    revealed_roots: set[str] | None = None,
    width: int = 800,
    height: int = 360,
) -> str:
    """Render a calm, overlap-free offline SVG service call map from saved nodes and edges."""
    if not nodes:
        return (
            '<div style="padding:20px;border:1px solid #CBD5E1;border-radius:10px;'
            'background:#FFFFFF;color:#334155;">No observed service calls for this incident.</div>'
        )

    graph = nx.DiGraph()
    node_map = {str(row["service"]): row for row in nodes}
    for svc in sorted(node_map.keys()):
        graph.add_node(svc)

    weight_field = "soft_abn_weight" if active_method == "soft_care" else "care_abn_weight"
    rank_field = "soft_rank" if active_method == "soft_care" else "care_rank"

    for edge in edges:
        src = str(edge["source"])
        dst = str(edge["target"])
        if src in node_map and dst in node_map:
            graph.add_edge(src, dst, weight=max(0.1, float(edge.get(weight_field, 0.0))))

    coords = _compute_non_overlapping_coords(graph, node_map, rank_field, width=width, height=height)

    max_edge_weight = max((float(edge.get(weight_field, 0.0)) for edge in edges), default=1.0)
    max_edge_weight = max(max_edge_weight, 1e-6)
    revealed_set = revealed_roots or set()
    edge_pairs = {(str(edge["source"]), str(edge["target"])) for edge in edges}

    svg_parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        'style="max-width:100%;height:auto;display:block;background:#FFFFFF;border:1px solid #CBD5E1;border-radius:10px;font-family:sans-serif;" '
        'xmlns="http://www.w3.org/2000/svg">',
        "<defs>",
        '<marker id="arrow-muted" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#94A3B8" /></marker>',
        '<marker id="arrow-abn" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#0F766E" /></marker>',
        "</defs>",
    ]

    for edge in edges:
        src = str(edge["source"])
        dst = str(edge["target"])
        if src not in coords or dst not in coords or src == dst:
            continue
        x1, y1 = coords[src]
        x2, y2 = coords[dst]
        dx = x2 - x1
        dy = y2 - y1
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            continue
        r_margin = 20.0
        sx = x1 + (dx / dist) * r_margin
        sy = y1 + (dy / dist) * r_margin
        ex = x2 - (dx / dist) * r_margin
        ey = y2 - (dy / dist) * r_margin

        # Curve edges gently so bidirectional links and long horizontal jumps stay visually distinct.
        ux, uy = -dy / dist, dx / dist
        has_reverse = (dst, src) in edge_pairs
        curve_offset = 24.0 if has_reverse else 14.0
        cx_ctrl = (sx + ex) / 2.0 + ux * curve_offset
        cy_ctrl = (sy + ey) / 2.0 + uy * curve_offset

        w_val = float(edge.get(weight_field, 0.0))
        norm_w = w_val / max_edge_weight
        stroke_w = 1.3 + 2.8 * norm_w
        is_heavy = w_val > 1.0
        stroke_color = "#0F766E" if is_heavy else "#94A3B8"
        opacity = 0.85 if is_heavy else 0.50
        marker = "url(#arrow-abn)" if is_heavy else "url(#arrow-muted)"
        tooltip = escape(
            f"{src} -> {dst} | calls={edge['raw_calls']} | abnormal weight={w_val:.2f}"
        )
        svg_parts.append(
            f'<path d="M {sx:.1f} {sy:.1f} Q {cx_ctrl:.1f} {cy_ctrl:.1f} {ex:.1f} {ey:.1f}" '
            f'fill="none" stroke="{stroke_color}" stroke-width="{stroke_w:.2f}" stroke-opacity="{opacity:.2f}" '
            f'marker-end="{marker}"><title>{tooltip}</title></path>'
        )

    compact_mode = len(node_map) > 12
    font_size = 9.5 if compact_mode else 12.0
    mid_y = height / 2.0
    for svc, row in sorted(node_map.items()):
        cx, cy = coords[svc]
        rank_val = row.get(rank_field)
        is_revealed_root = svc in revealed_set
        if is_revealed_root:
            fill, border, radius = "#FECACA", "#DC2626", 17 if compact_mode else 19
        elif rank_val is not None and rank_val <= 3:
            fill, border, radius = "#CCFBF1", "#0F766E", 15 if compact_mode else 17
        elif rank_val is not None and rank_val <= 5:
            fill, border, radius = "#FEF3C7", "#D97706", 14 if compact_mode else 15
        else:
            fill, border, radius = "#E2E8F0", "#64748B", 11 if compact_mode else 13

        rank_text = f"#{rank_val}" if rank_val is not None else "-"
        tooltip = escape(
            f"{svc} | Rank {rank_text} | Score={row['soft_score' if active_method == 'soft_care' else 'care_score']:.4f}"
        )
        svg_parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius}" fill="{fill}" '
            f'stroke="{border}" stroke-width="2.2"><title>{tooltip}</title></circle>'
        )
        short_name = _short_service_label(svc)
        label = f"{short_name} ({rank_text})" if (rank_val is not None and rank_val <= 5) or is_revealed_root else short_name
        # Put upper-half labels above nodes so edges between rows never cross label text.
        place_above = (not compact_mode) and (cy < mid_y)
        label_y = (cy - radius - 8.0) if place_above else (cy + radius + 14.0)
        svg_parts.append(
            f'<text x="{cx:.1f}" y="{label_y:.1f}" text-anchor="middle" '
            f'font-size="{font_size}" font-weight="600" fill="#0F172A" '
            'stroke="#FFFFFF" stroke-width="3.5" paint-order="stroke">'
            f"{escape(label)}</text>"
        )

    svg_parts.append("</svg>")
    return "\n".join(svg_parts)


def _compute_non_overlapping_coords(
    graph: nx.DiGraph,
    node_map: dict[str, dict[str, Any]],
    rank_field: str,
    width: int,
    height: int,
) -> dict[str, tuple[float, float]]:
    """Compute spread-out SVG pixel coordinates with label-box overlap repulsion."""
    ordered = sorted(
        node_map.keys(),
        key=lambda svc: (
            node_map[svc].get(rank_field) if node_map[svc].get(rank_field) is not None else 10_000,
            svc,
        ),
    )
    node_count = len(ordered)
    if node_count == 1:
        return {ordered[0]: (width / 2.0, height / 2.0)}

    pad_x = 90.0
    pad_y = 48.0
    min_x, max_x = pad_x, width - pad_x
    min_y, max_y = pad_y, height - pad_y - 16.0

    # Stagger <= 12 nodes across 2-3 offset rows so edges never collapse onto one horizontal line.
    if node_count <= 12:
        row_split = 3 if node_count <= 6 else (4 if node_count <= 8 else 5)
        rows = math.ceil(node_count / row_split)
        coords: dict[str, list[float]] = {}
        for idx, svc in enumerate(ordered):
            row_idx = idx // row_split
            col_idx = idx % row_split
            row_count = row_split if row_idx < rows - 1 else (node_count - row_idx * row_split)
            # Stagger odd rows slightly so vertical and diagonal calls look crisp and separate.
            x_frac = (col_idx + (0.65 if row_idx % 2 == 1 and row_count < row_split else 0.5)) / max(
                row_count + (0.3 if row_idx % 2 == 1 and row_count < row_split else 0.0), 1.0
            )
            y_frac = 0.26 if rows == 2 and row_idx == 0 else (0.74 if rows == 2 else (row_idx + 0.5) / max(rows, 1))
            coords[svc] = [min_x + x_frac * (max_x - min_x), min_y + y_frac * (max_y - min_y)]
        return {svc: (xy[0], xy[1]) for svc, xy in coords.items()}

    # Larger full graphs use grid + spring initialization followed by box repulsion.
    undirected = graph.to_undirected()
    raw_pos = nx.spring_layout(undirected, seed=42, k=2.0 / math.sqrt(node_count))
    xs = [float(coord[0]) for coord in raw_pos.values()]
    ys = [float(coord[1]) for coord in raw_pos.values()]
    span_x = max(max(xs) - min(xs), 1e-6)
    span_y = max(max(ys) - min(ys), 1e-6)
    lo_x, lo_y = min(xs), min(ys)

    coords = {
        svc: [
            min_x + ((float(raw_pos[svc][0]) - lo_x) / span_x) * (max_x - min_x),
            min_y + ((float(raw_pos[svc][1]) - lo_y) / span_y) * (max_y - min_y),
        ]
        for svc in ordered
    }
    min_dx = 105.0
    min_dy = 36.0
    for _ in range(120):
        for i in range(node_count):
            for j in range(i + 1, node_count):
                s1, s2 = ordered[i], ordered[j]
                dx = coords[s2][0] - coords[s1][0]
                dy = coords[s2][1] - coords[s1][1]
                if abs(dx) < min_dx and abs(dy) < min_dy:
                    push_x = (min_dx - abs(dx)) * 0.25 * (1.0 if dx >= 0 else -1.0)
                    push_y = (min_dy - abs(dy)) * 0.25 * (1.0 if dy >= 0 else -1.0)
                    coords[s1][0] = max(min_x, min(max_x, coords[s1][0] - push_x))
                    coords[s2][0] = max(min_x, min(max_x, coords[s2][0] + push_x))
                    coords[s1][1] = max(min_y, min(max_y, coords[s1][1] - push_y))
                    coords[s2][1] = max(min_y, min(max_y, coords[s2][1] + push_y))
    return {svc: (xy[0], xy[1]) for svc, xy in coords.items()}


def build_primary_r1_dataframe(heldout_summary: dict[str, Any]) -> pd.DataFrame:
    """Build tidy DataFrame of Soft-CARE vs CARE primary R@1 (%) and 95% CIs across noise levels."""
    main = heldout_summary["single_root_main"]
    tests = {(row["noise_rate"], row["baseline"]): row for row in main["paired_tests_12_holm"]["r1"]}
    rows: list[dict[str, Any]] = []
    for nr_key, mdict in main["by_noise"].items():
        noise_pct = int(round(float(nr_key) * 100))
        test = tests[(nr_key, "care_blend_0")]
        for mid in ("care_blend_0", "soft_care_frozen"):
            stat = mdict[mid]["r1"]
            rows.append(
                {
                    "noise_pct": noise_pct,
                    "noise_label": f"{noise_pct}%",
                    "method": METHOD_DISPLAY_NAMES[mid],
                    "r1_pct": round(stat["mean"] * 100.0, 2),
                    "ci_low_pct": round(stat["ci_low"] * 100.0, 2),
                    "ci_high_pct": round(stat["ci_high"] * 100.0, 2),
                    "diff_pct": round(test["mean_difference"] * 100.0, 2) if mid == "soft_care_frozen" else 0.0,
                    "holm_p_vs_care": test["holm_p_value"] if mid == "soft_care_frozen" else None,
                }
            )
    return pd.DataFrame(rows)


def build_all_methods_curve_dataframe(heldout_summary: dict[str, Any]) -> pd.DataFrame:
    """Build tidy DataFrame of all 5 methods across 0%-30% noise with R@K as percentages."""
    main = heldout_summary["single_root_main"]
    rows: list[dict[str, Any]] = []
    for nr_key, mdict in main["by_noise"].items():
        noise_pct = int(round(float(nr_key) * 100))
        for mid, metrics in mdict.items():
            rows.append(
                {
                    "noise_pct": noise_pct,
                    "method": METHOD_DISPLAY_NAMES[mid],
                    "R@1 (%)": round(metrics["r1"]["mean"] * 100.0, 2),
                    "R@3 (%)": round(metrics["r3"]["mean"] * 100.0, 2),
                    "R@5 (%)": round(metrics["r5"]["mean"] * 100.0, 2),
                    "MAR (lower is better)": round(metrics["mar"]["mean"], 3),
                }
            )
    return pd.DataFrame(rows)


def build_subgroup_dataframe(heldout_summary: dict[str, Any], section_key: str) -> pd.DataFrame:
    """Build tidy DataFrame of noise-averaged R@1 (%) and MAR per subgroup for the 3 core methods."""
    section = heldout_summary[section_key]
    rows: list[dict[str, Any]] = []
    for group_name, gdata in section.items():
        label = f"{group_name} (n={gdata['total_cases']})"
        for mid in ("plain_sbfl", "care_blend_0", "soft_care_frozen"):
            avg_metrics = gdata["overall_average"][mid]
            rows.append(
                {
                    "subgroup": label,
                    "method": METHOD_DISPLAY_NAMES[mid],
                    "R@1 (%)": round(avg_metrics["r1"] * 100.0, 2),
                    "R@3 (%)": round(avg_metrics["r3"] * 100.0, 2),
                    "R@5 (%)": round(avg_metrics["r5"] * 100.0, 2),
                    "MAR (lower is better)": round(avg_metrics["mar"], 3),
                }
            )
    return pd.DataFrame(rows)


def build_double_root_dataframe(heldout_summary: dict[str, Any]) -> pd.DataFrame:
    """Build tidy DataFrame for the 8 double-root held-out cases with R@K as percentages."""
    dbl = heldout_summary["double_root"]
    rows: list[dict[str, Any]] = []
    for nr_key, mdict in dbl["by_noise"].items():
        noise_pct = int(round(float(nr_key) * 100))
        for mid, metrics in mdict.items():
            rows.append(
                {
                    "noise_pct": noise_pct,
                    "method": METHOD_DISPLAY_NAMES[mid],
                    "Any R@1 (%)": round(metrics["r1"] * 100.0, 2),
                    "Both FR@2 (%)": round(metrics["fr2"] * 100.0, 2),
                    "Both FR@5 (%)": round(metrics["fr5"] * 100.0, 2),
                    "MAR (lower is better)": round(metrics["mar"], 3),
                }
            )
    return pd.DataFrame(rows)


def build_real_detector_dataframe(heldout_summary: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build DataFrames for Stage 1 detector stats and downstream RCA rankings as percentages."""
    det = heldout_summary["real_detector"]
    stat_rows = [
        {
            "Detector": name,
            "Precision (%)": round(info["precision"] * 100.0, 2),
            "Recall (%)": round(info["recall"] * 100.0, 2),
            "Flagged traces (%)": round(info["flagged_fraction"] * 100.0, 2),
            "Fallback (%)": round(info["fallback_fraction"] * 100.0, 2),
            "All-flagged cases": info["all_flagged_cases"],
        }
        for name, info in det["detector_stats"].items()
    ]
    rca_rows: list[dict[str, Any]] = []
    for det_name, mdict in det["results"].items():
        for mid, res in mdict.items():
            sr = res["single_root"]
            dr = res["double_root"]
            rca_rows.append(
                {
                    "Detector": det_name,
                    "Method": METHOD_DISPLAY_NAMES[mid],
                    "Single R@1 (%)": round(sr["r1"] * 100.0, 2),
                    "Single R@3 (%)": round(sr["r3"] * 100.0, 2),
                    "Single R@5 (%)": round(sr["r5"] * 100.0, 2),
                    "Single MAR (lower is better)": round(sr["mar"], 3),
                    "Double R@1 (%)": round(dr["r1"] * 100.0, 2),
                    "Double MAR (lower is better)": round(dr["mar"], 3),
                }
            )
    return pd.DataFrame(stat_rows), pd.DataFrame(rca_rows)
