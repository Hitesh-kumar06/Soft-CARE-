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
    "care_blend_0": "CARE (blend = 0)",
    "soft_care_frozen": "Soft-CARE (frozen)",
    "severity_only": "Severity only (b = 1)",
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
        summary = f"Full top-{len(overlap_services)} agreement (same #1 suspect)."
    elif top1_matches:
        summary = f"Moderate agreement (#1 matches; {overlap_count} of {cutoff} suspects overlap)."
    elif overlap_count > 0:
        summary = f"Partial agreement (#1 differs; {overlap_count} of {cutoff} suspects overlap)."
    else:
        summary = f"Disagreement (0 of {cutoff} top suspects overlap)."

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


def select_focused_graph_elements(
    nodes: Sequence[dict[str, Any]],
    edges: Sequence[dict[str, Any]],
    focus_roots: set[str],
    show_all: bool = False,
    fallback_limit: int = 12,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select top suspects plus 1-hop neighbors by default, or all nodes/edges when requested."""
    if show_all:
        return list(nodes), list(edges)

    if not focus_roots:
        ordered = sorted(nodes, key=lambda item: (-item.get("soft_score", 0.0), str(item["service"])))
        selected_names = {str(item["service"]) for item in ordered[:fallback_limit]}
    else:
        selected_names = set(focus_roots)
        for edge in edges:
            src = str(edge["source"])
            dst = str(edge["target"])
            if src in focus_roots:
                selected_names.add(dst)
            if dst in focus_roots:
                selected_names.add(src)

    filtered_nodes = [row for row in nodes if str(row["service"]) in selected_names]
    filtered_edges = [
        edge
        for edge in edges
        if str(edge["source"]) in selected_names and str(edge["target"]) in selected_names
    ]
    return filtered_nodes, filtered_edges


def build_service_map_svg(
    nodes: Sequence[dict[str, Any]],
    edges: Sequence[dict[str, Any]],
    active_method: str,
    revealed_roots: set[str] | None = None,
    width: int = 920,
    height: int = 520,
) -> str:
    """Render a calm, offline SVG service call map from saved nodes and edges."""
    if not nodes:
        return (
            '<div style="padding:24px;border:1px solid #E2E8F0;border-radius:10px;'
            'background:#F8FAFC;color:#475569;">No observed service calls for this incident.</div>'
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

    pos = _compute_calm_layout(graph)
    pad_x = 95.0
    pad_y = 65.0
    usable_w = width - 2 * pad_x
    usable_h = height - 2 * pad_y

    coords = {
        svc: (pad_x + xy[0] * usable_w, pad_y + xy[1] * usable_h) for svc, xy in pos.items()
    }

    max_edge_weight = max((float(edge.get(weight_field, 0.0)) for edge in edges), default=1.0)
    max_edge_weight = max(max_edge_weight, 1e-6)
    revealed_set = revealed_roots or set()

    svg_parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        'style="background:#F8FAFC;border:1px solid #CBD5E1;border-radius:10px;font-family:sans-serif;" '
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
        # Shorten start/end slightly so arrows stop cleanly at node circle boundaries.
        r_margin = 20.0
        sx = x1 + (dx / dist) * r_margin
        sy = y1 + (dy / dist) * r_margin
        ex = x2 - (dx / dist) * r_margin
        ey = y2 - (dy / dist) * r_margin

        w_val = float(edge.get(weight_field, 0.0))
        norm_w = w_val / max_edge_weight
        stroke_w = 1.2 + 3.2 * norm_w
        is_heavy = w_val > 1.0
        stroke_color = "#0F766E" if is_heavy else "#94A3B8"
        opacity = 0.80 if is_heavy else 0.45
        marker = "url(#arrow-abn)" if is_heavy else "url(#arrow-muted)"
        tooltip = escape(
            f"{src} -> {dst} | calls={edge['raw_calls']} | abn_w={w_val:.2f} | max_sev={edge['max_severity']:.2f}"
        )
        svg_parts.append(
            f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
            f'stroke="{stroke_color}" stroke-width="{stroke_w:.2f}" stroke-opacity="{opacity:.2f}" '
            f'marker-end="{marker}"><title>{tooltip}</title></line>'
        )

    for svc, row in sorted(node_map.items()):
        cx, cy = coords[svc]
        rank_val = row.get(rank_field)
        is_revealed_root = svc in revealed_set
        if is_revealed_root:
            fill, border, radius = "#FECACA", "#DC2626", 19
        elif rank_val is not None and rank_val <= 3:
            fill, border, radius = "#CCFBF1", "#0F766E", 17
        elif rank_val is not None and rank_val <= 5:
            fill, border, radius = "#FEF3C7", "#D97706", 15
        else:
            fill, border, radius = "#E2E8F0", "#64748B", 13

        rank_text = f"#{rank_val}" if rank_val is not None else "—"
        tooltip = escape(
            f"{svc} | Rank {rank_text} | Score={row['soft_score' if active_method == 'soft_care' else 'care_score']:.4f}"
        )
        svg_parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius}" fill="{fill}" '
            f'stroke="{border}" stroke-width="2.2"><title>{tooltip}</title></circle>'
        )
        label = f"{svc} ({rank_text})" if (rank_val is not None and rank_val <= 5) or is_revealed_root else svc
        svg_parts.append(
            f'<text x="{cx:.1f}" y="{cy + radius + 14:.1f}" text-anchor="middle" '
            'font-size="11.5" font-weight="600" fill="#0F172A" '
            'stroke="#F8FAFC" stroke-width="3" paint-order="stroke">'
            f"{escape(label)}</text>"
        )

    svg_parts.append("</svg>")
    return "\n".join(svg_parts)


def _compute_calm_layout(graph: nx.DiGraph) -> dict[str, tuple[float, float]]:
    """Compute deterministic [0, 1] x [0, 1] node coordinates for calm visualization."""
    if graph.number_of_nodes() == 1:
        node = next(iter(graph.nodes()))
        return {str(node): (0.5, 0.5)}
    undirected = graph.to_undirected()
    raw_pos = nx.spring_layout(undirected, seed=42, k=1.4 / math.sqrt(max(1, graph.number_of_nodes())))
    xs = [float(coord[0]) for coord in raw_pos.values()]
    ys = [float(coord[1]) for coord in raw_pos.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    return {
        str(node): ((float(xy[0]) - min_x) / span_x, (float(xy[1]) - min_y) / span_y)
        for node, xy in raw_pos.items()
    }


def build_primary_r1_dataframe(heldout_summary: dict[str, Any]) -> pd.DataFrame:
    """Build tidy DataFrame of Soft-CARE vs CARE primary R@1 and 95% CIs across noise levels."""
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
                    "r1": stat["mean"],
                    "ci_low": stat["ci_low"],
                    "ci_high": stat["ci_high"],
                    "diff_vs_care": test["mean_difference"] if mid == "soft_care_frozen" else 0.0,
                    "holm_p_vs_care": test["holm_p_value"] if mid == "soft_care_frozen" else None,
                }
            )
    return pd.DataFrame(rows)


def build_all_methods_curve_dataframe(heldout_summary: dict[str, Any]) -> pd.DataFrame:
    """Build tidy DataFrame of all 5 methods across 0%-30% noise for R@1, R@3, R@5, MAR."""
    main = heldout_summary["single_root_main"]
    rows: list[dict[str, Any]] = []
    for nr_key, mdict in main["by_noise"].items():
        noise_pct = int(round(float(nr_key) * 100))
        for mid, metrics in mdict.items():
            rows.append(
                {
                    "noise_pct": noise_pct,
                    "method": METHOD_DISPLAY_NAMES[mid],
                    "R@1": metrics["r1"]["mean"],
                    "R@3": metrics["r3"]["mean"],
                    "R@5": metrics["r5"]["mean"],
                    "MAR": metrics["mar"]["mean"],
                }
            )
    return pd.DataFrame(rows)


def build_subgroup_dataframe(heldout_summary: dict[str, Any], section_key: str) -> pd.DataFrame:
    """Build tidy DataFrame of noise-averaged R@1/MAR per fault type or category."""
    section = heldout_summary[section_key]
    rows: list[dict[str, Any]] = []
    for group_name, gdata in section.items():
        label = f"{group_name} (n={gdata['total_cases']})"
        for mid, avg_metrics in gdata["overall_average"].items():
            rows.append(
                {
                    "subgroup": label,
                    "method": METHOD_DISPLAY_NAMES[mid],
                    "R@1": avg_metrics["r1"],
                    "R@3": avg_metrics["r3"],
                    "R@5": avg_metrics["r5"],
                    "MAR": avg_metrics["mar"],
                }
            )
    return pd.DataFrame(rows)


def build_double_root_dataframe(heldout_summary: dict[str, Any]) -> pd.DataFrame:
    """Build tidy DataFrame for the 8 double-root held-out cases across noise levels."""
    dbl = heldout_summary["double_root"]
    rows: list[dict[str, Any]] = []
    for nr_key, mdict in dbl["by_noise"].items():
        noise_pct = int(round(float(nr_key) * 100))
        for mid, metrics in mdict.items():
            rows.append(
                {
                    "noise_pct": noise_pct,
                    "method": METHOD_DISPLAY_NAMES[mid],
                    "Any R@1": metrics["r1"],
                    "Both FR@2": metrics["fr2"],
                    "Both FR@5": metrics["fr5"],
                    "MAR": metrics["mar"],
                }
            )
    return pd.DataFrame(rows)


def build_real_detector_dataframe(heldout_summary: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build DataFrames for Stage 1 detector stats and downstream RCA rankings."""
    det = heldout_summary["real_detector"]
    stat_rows = [
        {
            "Detector": name,
            "Precision": info["precision"],
            "Recall": info["recall"],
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
                    "Single R@1": sr["r1"],
                    "Single R@3": sr["r3"],
                    "Single R@5": sr["r5"],
                    "Single MAR": sr["mar"],
                    "Double R@1": dr["r1"],
                    "Double MAR": dr["mar"],
                }
            )
    return pd.DataFrame(stat_rows), pd.DataFrame(rca_rows)
