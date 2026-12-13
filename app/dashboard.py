"""Part 7: Calm, read-only Streamlit dashboard for CARE vs Soft-CARE root-cause analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from care_rca.dashboard_data import (
    build_all_methods_curve_dataframe,
    build_double_root_dataframe,
    build_primary_r1_dataframe,
    build_real_detector_dataframe,
    build_service_map_svg,
    build_subgroup_dataframe,
    load_dashboard_index,
    load_heldout_results,
    load_incident_payload,
    load_reveal_secret,
    select_focused_graph_elements,
)

DASHBOARD_DIR = Path("results/dashboard")
HELDOUT_RESULTS_PATH = Path("results/part6_heldout_results.json")


def _apply_calm_theme() -> None:
    """Apply calm colors and generous spacing using lightweight CSS."""
    st.markdown(
        """
        <style>
        .stApp { background-color: #F8FAFC; color: #1E293B; }
        .calm-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 14px;
        }
        .provenance-bar {
            background-color: #F1F5F9;
            border-left: 4px solid #0F766E;
            border-radius: 6px;
            padding: 10px 14px;
            margin-bottom: 12px;
            font-size: 0.92rem;
            color: #334155;
        }
        .reveal-box {
            background-color: #FEF2F2;
            border: 1px solid #FCA5A5;
            border-radius: 8px;
            padding: 12px 16px;
            margin-top: 8px;
            margin-bottom: 14px;
            color: #7F1D1D;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _cached_index() -> dict[str, Any]:
    return load_dashboard_index(DASHBOARD_DIR)


@st.cache_data(show_spinner=False)
def _cached_incident(incident_id: str) -> dict[str, Any]:
    return load_incident_payload(DASHBOARD_DIR, incident_id)


@st.cache_data(show_spinner=False)
def _cached_heldout() -> dict[str, Any]:
    return load_heldout_results(HELDOUT_RESULTS_PATH)


def _render_provenance_banner(cond_data: dict[str, Any]) -> None:
    """Display exact label source, single-seed caveat, and dataset_label warning."""
    label_desc = cond_data["label_description"]
    if cond_data["is_real_detector"]:
        seed_note = (
            "Uses Stage 1 detector_label output directly (no synthetic flips). "
            "Results screen includes separate held-out evaluation for both real detectors."
        )
    else:
        seed_note = (
            "Per-incident rankings and service maps show one seed (seed 101), "
            "while the Results screen averages 5 seeds (101, 202, 303, 404, 505). "
            "Dataset labels (dataset_label) are synthetic benchmark annotations, not a real detector."
        )
    st.markdown(
        f'<div class="provenance-bar"><strong>Active labels:</strong> {label_desc}<br/>{seed_note}</div>',
        unsafe_allow_html=True,
    )


def _render_reveal_panel(incident_id: str, cond_data: dict[str, Any]) -> set[str]:
    """Handle blind gating and show revealed root causes + rank outcome on click."""
    if st.session_state.get("active_incident_for_reveal") != incident_id:
        st.session_state["active_incident_for_reveal"] = incident_id
        st.session_state["reveal_unlocked"] = False

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        if st.session_state.get("reveal_unlocked", False):
            if st.button("Hide true root cause", key=f"hide_{incident_id}"):
                st.session_state["reveal_unlocked"] = False
                st.rerun()
        else:
            if st.button("Reveal true root cause", type="primary", key=f"reveal_{incident_id}"):
                st.session_state["reveal_unlocked"] = True
                st.rerun()

    if not st.session_state.get("reveal_unlocked", False):
        with col_info:
            st.caption(
                "Case name, file path, fault type, and true root cause stay hidden until you press Reveal."
            )
        return set()

    secret = load_reveal_secret(DASHBOARD_DIR, incident_id)
    roots = list(secret["true_root_causes"])
    care_map = {row["service"]: row["worst_case_rank"] for row in cond_data["ranking_care"]}
    soft_map = {row["service"]: row["worst_case_rank"] for row in cond_data["ranking_soft_care"]}
    rank_notes = [
        f"{root}: CARE rank {care_map.get(root, 'unranked')} | Soft-CARE rank {soft_map.get(root, 'unranked')}"
        for root in roots
    ]
    st.markdown(
        f"""
        <div class="reveal-box">
          <strong>True root cause(s):</strong> {', '.join(roots)}<br/>
          <strong>Ranking outcome:</strong> {' ; '.join(rank_notes)}<br/>
          <strong>Case metadata:</strong> <code>{secret['case_id']}</code> |
          category: {secret['category']} | fault: {secret['fault_type']} |
          observable: {'yes' if secret['is_observable'] else 'no (absent from observed traces)'}
        </div>
        """,
        unsafe_allow_html=True,
    )
    return set(roots)


def _render_incident_screen(incident_id: str, cond_data: dict[str, Any]) -> None:
    """Screen 1: Plain-English incident summary, top-3 suspects, and closed trace details."""
    _render_provenance_banner(cond_data)
    overview = cond_data["overview"]
    agreement = cond_data["agreement"]

    flagged = overview["flagged_traces"]
    total = overview["total_traces"]
    metrics_text = (
        ", ".join(overview["dominant_metrics"])
        if overview["dominant_metrics"]
        else "no strong metric shift separated flagged vs unflagged traces"
    )
    top_link = overview["top_anomalous_link"]
    link_text = (
        f"{top_link['source']} -> {top_link['target']} (peak severity {top_link['max_severity']:.2f})"
        if top_link and top_link["max_severity"] > 1.0
        else "no elevated edge severity above baseline"
    )

    if flagged == 0:
        what_wrong = (
            f"0 of {total} traces were flagged under the active label setting across "
            f"{overview['observed_service_count']} observed services."
        )
    else:
        what_wrong = (
            f"{flagged} of {total} traces were flagged across {overview['observed_service_count']} services "
            f"({overview['observed_edge_count']} call links). Strongest shifted telemetry: {metrics_text}. "
            f"Highest single link severity: {link_text}."
        )

    st.markdown(
        f"""
        <div class="calm-card">
          <h4 style="margin-top:0;color:#0F172A;">Plain Summary ({incident_id})</h4>
          <p style="margin-bottom:8px;"><strong>What looks wrong:</strong> {what_wrong}</p>
          <p style="margin-bottom:0;"><strong>Method agreement:</strong> {agreement['summary']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_care, col_soft = st.columns(2)
    with col_care:
        st.markdown("**Top 3 suspects — CARE (blend = 0)**")
        care_top3 = [
            {
                "Rank": row["worst_case_rank"],
                "Service": row["service"],
                "Suspiciousness score": round(row["score"], 4),
            }
            for row in cond_data["ranking_care"][:3]
        ]
        st.dataframe(pd.DataFrame(care_top3), hide_index=True, width="stretch")

    with col_soft:
        st.markdown("**Top 3 suspects — Soft-CARE**")
        soft_top3 = [
            {
                "Rank": row["worst_case_rank"],
                "Rank change vs CARE": row["rank_change_vs_care"],
                "Service": row["service"],
                "Suspiciousness score": round(row["score"], 4),
            }
            for row in cond_data["ranking_soft_care"][:3]
        ]
        st.dataframe(pd.DataFrame(soft_top3), hide_index=True, width="stretch")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Traces", overview["total_traces"])
    k2.metric("Flagged traces", overview["flagged_traces"])
    k3.metric("Observed services", overview["observed_service_count"])
    k4.metric("Peak trace severity", f"{overview['max_severity']:.2f}")

    st.markdown("**Trace evidence score distribution (0 = normal-like, 1 = anomalous)**")
    bin_labels = [f"{i/10:.1f}–{(i+1)/10:.1f}" for i in range(10)]
    hist_df = pd.DataFrame(
        {"Evidence bin": bin_labels, "Traces": overview["evidence_histogram"]}
    )
    hist_chart = (
        alt.Chart(hist_df)
        .mark_bar(color="#0F766E", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Evidence bin:N", sort=bin_labels, title="Logistic evidence score"),
            y=alt.Y("Traces:Q", title="Trace count"),
            tooltip=["Evidence bin", "Traces"],
        )
        .properties(height=220)
    )
    st.altair_chart(hist_chart, width="stretch")

    with st.expander("Show details (sample traces and severity percentiles)", expanded=False):
        st.write(
            f"Median trace severity: `{overview['median_severity']}` | "
            f"90th percentile severity: `{overview['p90_severity']}` | "
            f"Total invocations: `{overview['invocation_count']}`"
        )
        sample_df = pd.DataFrame(cond_data["trace_samples"]).rename(
            columns={
                "trace_label": "Trace",
                "hop_count": "Hops",
                "input_label": "Input label",
                "mean_severity": "Mean severity",
                "evidence_score": "Evidence (0-1)",
                "soft_weight": "Soft-CARE weight",
                "top_edge": "Most severe call link",
            }
        )
        st.dataframe(sample_df, hide_index=True, width="stretch")


def _render_service_map_screen(
    cond_data: dict[str, Any],
    revealed_roots: set[str],
) -> None:
    """Screen 2: Focused service call map (top suspects + neighbors by default)."""
    _render_provenance_banner(cond_data)
    c1, c2 = st.columns([2, 1])
    with c1:
        view_mode = st.radio(
            "Map scope",
            ["Top suspects and neighbours (default)", "Show all services"],
            horizontal=True,
        )
    with c2:
        map_method = st.radio(
            "Highlight ranking from",
            ["Soft-CARE", "CARE"],
            horizontal=True,
        )

    show_all = view_mode == "Show all services"
    active_key = "soft_care" if map_method == "Soft-CARE" else "care"

    top_suspects = {
        row["service"] for row in cond_data["ranking_care"][:3]
    } | {row["service"] for row in cond_data["ranking_soft_care"][:3]}
    top_suspects |= revealed_roots

    graph_data = cond_data["graph"]
    nodes, edges = select_focused_graph_elements(
        graph_data["nodes"],
        graph_data["edges"],
        focus_roots=top_suspects,
        show_all=show_all,
    )

    st.caption(
        f"Showing {len(nodes)} of {len(graph_data['nodes'])} services and "
        f"{len(edges)} of {len(graph_data['edges'])} call links. "
        "Legend: Teal = top 3 suspect | Amber = rank 4–5 | Slate = neighbour/other"
        + (" | Red = revealed root cause" if revealed_roots else "")
    )
    svg_html = build_service_map_svg(
        nodes=nodes,
        edges=edges,
        active_method=active_key,
        revealed_roots=revealed_roots,
    )
    st.iframe(
        f'<html><body style="margin:0;padding:0;background:transparent;">{svg_html}</body></html>',
        height=540,
    )

    with st.expander("Show details (call link weights and PageRank scores)", expanded=False):
        edge_df = pd.DataFrame(edges).rename(
            columns={
                "source": "Caller",
                "target": "Callee",
                "raw_calls": "Calls",
                "care_abn_weight": "CARE abnormal weight",
                "soft_abn_weight": "Soft-CARE abnormal weight",
                "care_norm_weight": "CARE normal weight",
                "soft_norm_weight": "Soft-CARE normal weight",
                "max_severity": "Peak severity",
            }
        )
        st.dataframe(edge_df, hide_index=True, width="stretch")


def _render_ranking_screen(
    cond_data: dict[str, Any],
    revealed_roots: set[str],
) -> None:
    """Screen 3: Side-by-side CARE and Soft-CARE rankings with technical details closed."""
    _render_provenance_banner(cond_data)
    st.caption(
        "Plain view shows ranks, score, and word/arrow rank movement (`↑ up`, `↓ down`, `— same`). "
        "Open `Show details` below for weighted coverage counts and PageRank importance."
    )

    care_df = pd.DataFrame(
        [
            {
                "Rank": row["worst_case_rank"],
                "Service": f"* {row['service']}" if row["service"] in revealed_roots else row["service"],
                "Suspiciousness score": round(row["score"], 4),
            }
            for row in cond_data["ranking_care"]
        ]
    )
    soft_df = pd.DataFrame(
        [
            {
                "Rank": row["worst_case_rank"],
                "Rank change": row["rank_change_vs_care"],
                "Service": f"* {row['service']}" if row["service"] in revealed_roots else row["service"],
                "Suspiciousness score": round(row["score"], 4),
            }
            for row in cond_data["ranking_soft_care"]
        ]
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("CARE (blend = 0)")
        st.dataframe(care_df, hide_index=True, width="stretch")
    with col_right:
        st.subheader("Soft-CARE (frozen: b=0.25, m=3.5, s=2.0)")
        st.dataframe(soft_df, hide_index=True, width="stretch")

    with st.expander("Show details (Oef, Onf, Oep, Onp and PageRank node importance)", expanded=False):
        detail_tab1, detail_tab2 = st.tabs(["Soft-CARE details", "CARE details"])
        rename_map = {
            "worst_case_rank": "Rank",
            "service": "Service",
            "score": "Score",
            "o_ef": "Oef (weighted)",
            "o_nf": "Onf (weighted)",
            "o_ep": "Oep (weighted)",
            "o_np": "Onp (weighted)",
            "abnormal_importance": "Abnormal PageRank",
            "normal_importance": "Normal PageRank",
        }
        cols = [
            "worst_case_rank",
            "service",
            "score",
            "o_ef",
            "o_nf",
            "o_ep",
            "o_np",
            "abnormal_importance",
            "normal_importance",
        ]
        with detail_tab1:
            df_soft_det = pd.DataFrame(cond_data["ranking_soft_care"])[cols].rename(columns=rename_map)
            st.dataframe(df_soft_det, hide_index=True, width="stretch")
        with detail_tab2:
            df_care_det = pd.DataFrame(cond_data["ranking_care"])[cols].rename(columns=rename_map)
            st.dataframe(df_care_det, hide_index=True, width="stretch")


def _render_results_screen(heldout_summary: dict[str, Any]) -> None:
    """Screen 4: Saved Part 6 held-out accuracy, noise, subgroup, and real-detector charts."""
    st.markdown(
        '<div class="provenance-bar"><strong>Held-out evaluation (140 unseen cases):</strong> '
        "Noisy label curves average 5 random seeds (101, 202, 303, 404, 505) per noise level. "
        "R@K uses all 132 single-root cases (<code>user_delay_0430</code> counts as a miss); "
        "MAR uses the 131 observable cases.</div>",
        unsafe_allow_html=True,
    )

    st.subheader("Primary result: Single-root R@1 — Soft-CARE vs CARE (95% bootstrap CIs)")
    primary_df = build_primary_r1_dataframe(heldout_summary)
    color_scale = alt.Scale(
        domain=["CARE (blend = 0)", "Soft-CARE (frozen)"],
        range=["#64748B", "#0F766E"],
    )
    band = (
        alt.Chart(primary_df)
        .mark_errorband()
        .encode(
            x=alt.X("noise_pct:Q", title="Label flip noise (%)"),
            y=alt.Y("ci_low:Q", title="Recall@1"),
            y2="ci_high:Q",
            color=alt.Color("method:N", scale=color_scale, title="Method"),
        )
    )
    line = (
        alt.Chart(primary_df)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x="noise_pct:Q",
            y="r1:Q",
            color=alt.Color("method:N", scale=color_scale, title="Method"),
            tooltip=["noise_label", "method", alt.Tooltip("r1:Q", format=".4f"), alt.Tooltip("holm_p_vs_care:Q", format=".5f")],
        )
    )
    st.altair_chart((band + line).properties(height=300), width="stretch")

    st.subheader("Noise robustness across all 5 methods")
    metric_choice = st.radio(
        "Metric", ["R@1", "R@3", "R@5", "MAR"], horizontal=True, key="results_metric_choice"
    )
    curves_df = build_all_methods_curve_dataframe(heldout_summary)
    all_scale = alt.Scale(
        domain=[
            "Soft-CARE (frozen)",
            "CARE (blend = 0)",
            "Plain SBFL",
            "Severity only (b = 1)",
            "Severity-once ablation",
        ],
        range=["#0F766E", "#475569", "#94A3B8", "#D97706", "#2563EB"],
    )
    curve_chart = (
        alt.Chart(curves_df)
        .mark_line(point=True, strokeWidth=2.2)
        .encode(
            x=alt.X("noise_pct:Q", title="Label flip noise (%)"),
            y=alt.Y(f"{metric_choice}:Q", title=metric_choice),
            color=alt.Color("method:N", scale=all_scale, title="Method"),
            tooltip=["noise_pct", "method", alt.Tooltip(f"{metric_choice}:Q", format=".4f")],
        )
        .properties(height=300)
    )
    st.altair_chart(curve_chart, width="stretch")

    col_ft, col_cat = st.columns(2)
    with col_ft:
        st.markdown("**Average R@1 by fault type (6 noise levels)**")
        ft_df = build_subgroup_dataframe(heldout_summary, "by_fault_type")
        ft_chart = (
            alt.Chart(ft_df[ft_df["method"].isin(["CARE (blend = 0)", "Soft-CARE (frozen)", "Plain SBFL"])])
            .mark_bar()
            .encode(
                x=alt.X("method:N", title=None, axis=alt.Axis(labels=False)),
                y=alt.Y("R@1:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("method:N", scale=all_scale, title="Method"),
                column=alt.Column("subgroup:N", title="Fault type"),
                tooltip=["subgroup", "method", alt.Tooltip("R@1:Q", format=".4f"), alt.Tooltip("MAR:Q", format=".3f")],
            )
            .properties(height=210, width=110)
        )
        st.altair_chart(ft_chart)

    with col_cat:
        st.markdown("**Average R@1 by category (6 noise levels)**")
        cat_df = build_subgroup_dataframe(heldout_summary, "by_category")
        cat_chart = (
            alt.Chart(cat_df[cat_df["method"].isin(["CARE (blend = 0)", "Soft-CARE (frozen)", "Plain SBFL"])])
            .mark_bar()
            .encode(
                x=alt.X("method:N", title=None, axis=alt.Axis(labels=False)),
                y=alt.Y("R@1:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("method:N", scale=all_scale, title="Method"),
                column=alt.Column("subgroup:N", title="Category"),
                tooltip=["subgroup", "method", alt.Tooltip("R@1:Q", format=".4f"), alt.Tooltip("MAR:Q", format=".3f")],
            )
            .properties(height=210, width=110)
        )
        st.altair_chart(cat_chart)

    tab_dbl, tab_det = st.tabs(["Double-root (8 cases)", "Real Stage 1 detector"])
    with tab_dbl:
        dbl_df = build_double_root_dataframe(heldout_summary)
        dbl_chart = (
            alt.Chart(dbl_df)
            .mark_line(point=True, strokeWidth=2)
            .encode(
                x=alt.X("noise_pct:Q", title="Label flip noise (%)"),
                y=alt.Y("Any R@1:Q", title="Any-root R@1"),
                color=alt.Color("method:N", scale=all_scale, title="Method"),
                tooltip=["noise_pct", "method", alt.Tooltip("Any R@1:Q", format=".4f"), alt.Tooltip("Both FR@2:Q", format=".4f")],
            )
            .properties(height=260)
        )
        st.altair_chart(dbl_chart, width="stretch")
    with tab_det:
        det_stats_df, det_rca_df = build_real_detector_dataframe(heldout_summary)
        st.markdown("**Stage 1 detector quality on 140 held-out cases**")
        st.dataframe(det_stats_df, hide_index=True, width="stretch")
        st.markdown("**Downstream localization using real Stage 1 detector labels**")
        st.dataframe(det_rca_df, hide_index=True, width="stretch")


def main() -> None:
    """Entry point for the read-only Soft-CARE Streamlit dashboard."""
    st.set_page_config(page_title="Soft-CARE Incident Explorer", layout="wide")
    _apply_calm_theme()

    st.title("Soft-CARE Root-Cause Explorer")
    st.caption(
        "Read-only view of pre-exported held-out incidents and evaluation tables. "
        "Root causes stay blinded until Reveal."
    )

    if not (DASHBOARD_DIR / "incident_index.json").is_file() or not HELDOUT_RESULTS_PATH.is_file():
        st.error(
            "Saved dashboard files not found. Run `python scripts/export_dashboard_data.py` first."
        )
        return

    index_data = _cached_index()
    heldout_summary = _cached_heldout()

    incident_ids = [row["incident_id"] for row in index_data["incidents"]]
    conditions = index_data["conditions"]
    cond_titles = {c["condition_id"]: c["title"] for c in conditions}
    cond_ids = [c["condition_id"] for c in conditions]
    default_cond_idx = cond_ids.index(index_data.get("default_condition_id", "clean_0"))

    with st.sidebar:
        st.header("Incident Controls")
        selected_incident_id = st.selectbox("Anonymous incident ID", incident_ids, index=0)
        selected_cond_id = st.selectbox(
            "Label / noise condition",
            cond_ids,
            index=default_cond_idx,
            format_func=lambda cid: cond_titles[cid],
        )
        st.caption(
            "Default is 0% noise. Incident rankings use seed 101 for noisy runs; "
            "the Results screen averages 5 seeds."
        )

    incident_payload = _cached_incident(selected_incident_id)
    cond_data = incident_payload["conditions"][selected_cond_id]

    tab_inc, tab_map, tab_rank, tab_results = st.tabs(
        ["Incident", "Service map", "Ranking", "Results"]
    )

    with tab_inc:
        revealed_roots = _render_reveal_panel(selected_incident_id, cond_data)
        _render_incident_screen(selected_incident_id, cond_data)

    with tab_map:
        _render_service_map_screen(cond_data, revealed_roots)

    with tab_rank:
        _render_ranking_screen(cond_data, revealed_roots)

    with tab_results:
        _render_results_screen(heldout_summary)


if __name__ == "__main__":
    main()
