"""Part 7: Calm, light-themed, read-only Streamlit dashboard for CARE vs Soft-CARE."""

from __future__ import annotations

from html import escape
import importlib
import os
from pathlib import Path
import sys
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import care_rca.dashboard_data as _dashboard_data_module

# Keep Streamlit hot-reloads in sync when src/care_rca/dashboard_data.py changes.
importlib.reload(_dashboard_data_module)

from care_rca.dashboard_data import (
    build_all_methods_curve_dataframe,
    build_double_root_dataframe,
    build_primary_r1_dataframe,
    build_real_detector_dataframe,
    build_service_map_svg,
    build_subgroup_dataframe,
    compute_top_k_agreement,
    format_plain_metric_list,
    load_dashboard_index,
    load_heldout_results,
    load_incident_payload,
    load_reveal_secret,
    normalize_display_service_name,
    normalize_incident_condition_for_display,
    select_focused_graph_elements,
)
from care_rca.explainer import (
    audit_explanation,
    build_explainer_context,
    load_api_key_from_env,
    log_action_decision,
    run_fake_explainer,
    run_gemini_explainer,
)

DASHBOARD_DIR = Path("results/dashboard")
HELDOUT_RESULTS_PATH = Path("results/part6_heldout_results.json")
POSTHOC_PAPER_RESULTS_PATH = Path("results/posthoc_paper_heldout_results.json")
STAGE4_SUMMARY_PATH = Path("results/care_stage4_summary.json")
STAGE4_INVESTIGATION_PATH = Path("results/care_stage4_investigation.json")
SUSPECT_EVIDENCE_PATH = DASHBOARD_DIR / "suspect_evidence.json"
ACTION_DECISIONS_LOG_PATH = Path("results/part8_action_decisions.jsonl")


def _is_local_action_logging_enabled() -> bool:
    """Persist Approve/Reject decisions locally only when CARE_LOCAL_ACTION_LOG=1 is set."""
    return os.environ.get("CARE_LOCAL_ACTION_LOG", "").strip() == "1"

CONDITION_SELECT_LABELS = {
    "clean_0": "0% noise (clean labels)",
    "noise_10": "10% noise (1 test run)",
    "noise_20": "20% noise (1 test run)",
    "noise_30": "30% noise (1 test run)",
    "real_authors": "Real detector (Stage 1)",
}

CONDITION_PLAIN_LABELS = {
    "clean_0": "0% added label errors (clean benchmark labels)",
    "noise_10": "10% random label errors (1 test run)",
    "noise_20": "20% random label errors (1 test run)",
    "noise_30": "30% random label errors (1 test run)",
    "real_authors": "Automatic threshold detector (real Stage 1 output)",
}


def _apply_calm_theme() -> None:
    """Apply calm spacing and explicit high-contrast light styling."""
    st.markdown(
        """
        <style>
        .calm-card {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 14px;
            color: #1E293B;
        }
        .check-first-banner {
            background-color: #CCFBF1;
            border-left: 5px solid #0F766E;
            border-radius: 8px;
            padding: 12px 16px;
            margin-bottom: 12px;
            font-size: 1.02rem;
            color: #0F172A;
        }
        .provenance-bar {
            background-color: #F1F5F9;
            border-left: 4px solid #475569;
            border-radius: 6px;
            padding: 10px 14px;
            margin-bottom: 12px;
            font-size: 0.92rem;
            color: #1E293B;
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
        table.calm-table {
            width: 100%;
            border-collapse: collapse;
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 8px;
            font-size: 0.88rem;
            color: #1E293B;
            margin-bottom: 10px;
        }
        table.calm-table th {
            background-color: #F1F5F9;
            color: #334155;
            font-weight: 600;
            text-align: left;
            padding: 6px 7px;
            border-bottom: 1px solid #CBD5E1;
            font-size: 0.84rem;
        }
        table.calm-table td {
            padding: 5px 7px;
            border-bottom: 1px solid #E2E8F0;
            font-size: 0.84rem;
        }
        table.calm-table tr:last-child td {
            border-bottom: none;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_clean_table(df: pd.DataFrame, right_align_cols: set[str] | None = None) -> None:
    """Render a compact responsive HTML table that fits cleanly without clipping or scrollbars."""
    align_right = right_align_cols or set()
    headers = "".join(
        f'<th style="text-align:{"right" if col in align_right else "left"};">{escape(str(col))}</th>'
        for col in df.columns
    )
    rows_html: list[str] = []
    for _, row in df.iterrows():
        cells = "".join(
            f'<td style="text-align:{"right" if col in align_right else "left"};'
            f'{"white-space:nowrap;" if col in {"#", "Move", "Score"} else ""}'
            f'font-variant-numeric:tabular-nums;">{escape(str(row[col]))}</td>'
            for col in df.columns
        )
        rows_html.append(f"<tr>{cells}</tr>")
    st.markdown(
        f'<div style="width:100%;overflow-x:auto;"><table class="calm-table"><thead><tr>{headers}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></div>',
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


@st.cache_data(show_spinner=False)
def _cached_suspect_evidence() -> dict[str, Any]:
    if not SUSPECT_EVIDENCE_PATH.is_file():
        return {}
    import json

    return json.loads(SUSPECT_EVIDENCE_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _cached_optional_json(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    if not path.is_file():
        return {}
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def _render_provenance_banner(cond_data: dict[str, Any]) -> None:
    """Display exact label source, single-run caveat, and synthetic dataset warning in plain words."""
    cid = cond_data["condition_id"]
    plain_title = CONDITION_PLAIN_LABELS.get(cid, cond_data["title"])
    if cond_data["is_real_detector"]:
        note = (
            "Uses this project's automatic threshold detector labels with no added synthetic noise. "
            "Compare overall detector accuracy on the Results tab."
        )
    else:
        note = (
            "Incident views show one noise test run (seed 101); the Results tab averages 5 runs. "
            "These benchmark fault labels come from dataset recordings, not a real runtime detector."
        )
    st.markdown(
        f'<div class="provenance-bar"><strong>Active label input:</strong> {escape(plain_title)}<br/>{escape(note)}</div>',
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
    roots = [normalize_display_service_name(svc) for svc in secret["true_root_causes"]]
    care_map = {row["service"]: row["worst_case_rank"] for row in cond_data["ranking_care"]}
    soft_map = {row["service"]: row["worst_case_rank"] for row in cond_data["ranking_soft_care"]}
    rank_notes = [
        f"{root}: CARE rank {care_map.get(root, 'unranked')} | Soft-CARE rank {soft_map.get(root, 'unranked')}"
        for root in roots
    ]
    st.markdown(
        f"""
        <div class="reveal-box">
          <strong>True root cause(s):</strong> {escape(', '.join(roots))}<br/>
          <strong>Ranking outcome:</strong> {escape(' ; '.join(rank_notes))}<br/>
          <strong>Case metadata:</strong> <code>{escape(secret['case_id'])}</code> |
          category: {escape(secret['category'])} | fault: {escape(secret['fault_type'])} |
          observable: {'yes' if secret['is_observable'] else 'no (absent from observed traces)'}
        </div>
        """,
        unsafe_allow_html=True,
    )
    return set(roots)


def _render_incident_screen(incident_id: str, cond_data: dict[str, Any]) -> None:
    """Screen 1: Check-first callout, plain summary, top-3 suspects, and closed technical details."""
    _render_provenance_banner(cond_data)
    overview = cond_data["overview"]
    agreement = compute_top_k_agreement(
        cond_data["ranking_care"], cond_data["ranking_soft_care"], cutoff=3
    )

    care_top3 = cond_data["ranking_care"][:3]
    soft_top3 = cond_data["ranking_soft_care"][:3]
    soft_first = soft_top3[0]["service"] if soft_top3 else "none ranked"
    care_first = care_top3[0]["service"] if care_top3 else "none ranked"

    if soft_first == care_first:
        check_first_msg = f"Check first: {soft_first} (a suspect, not confirmed)."
    else:
        check_first_msg = (
            f"Check first: {soft_first} (Soft-CARE #1) or {care_first} (CARE #1) "
            "— both are suspects, not confirmed."
        )

    st.markdown(
        f'<div class="check-first-banner"><strong>{escape(check_first_msg)}</strong></div>',
        unsafe_allow_html=True,
    )

    flagged = overview["flagged_traces"]
    total = overview["total_traces"]
    hist_bins = overview["evidence_histogram"]
    strongly_abnormal_count = sum(hist_bins[7:])

    if flagged == 0:
        what_wrong = (
            f"0 of {total} requests were flagged by the selected labels across "
            f"{overview['observed_service_count']} services."
        )
    else:
        plain_metrics = format_plain_metric_list(overview["dominant_metrics"])
        shift_sentence = (
            f"Most shifted measurements: {', '.join(plain_metrics)}."
            if plain_metrics
            else "No single performance measurement stood out strongly."
        )
        what_wrong = (
            f"{flagged} of {total} requests were flagged by the selected labels across "
            f"{overview['observed_service_count']} services. {shift_sentence}"
        )

    evidence_sentence = (
        f"{strongly_abnormal_count} of {total} requests look strongly abnormal based on historical trace "
        "severity (score 0.7 or higher out of 1.0). Because strongly abnormal is measured separately "
        "from the selected labels, the two counts can differ."
    )

    st.markdown(
        f"""
        <div class="calm-card">
          <h4 style="margin-top:0;margin-bottom:8px;color:#0F172A;">Incident Summary ({escape(incident_id)})</h4>
          <p style="margin-bottom:6px;"><strong>What looks wrong:</strong> {escape(what_wrong)}</p>
          <p style="margin-bottom:6px;"><strong>How many requests look strongly abnormal:</strong> {escape(evidence_sentence)}</p>
          <p style="margin-bottom:0;"><strong>Do CARE and Soft-CARE agree?</strong> {escape(agreement['summary'])}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_soft, col_care = st.columns([1.22, 1.0])
    with col_soft:
        st.markdown("**Top 3 suspects — Soft-CARE**")
        soft_df = pd.DataFrame(
            [
                {
                    "#": row["worst_case_rank"],
                    "Move": row["rank_change_vs_care"],
                    "Service": row["service"],
                    "Score": f"{row['score']:.4f}",
                }
                for row in soft_top3
            ]
        )
        _render_clean_table(soft_df, right_align_cols={"#", "Score"})

    with col_care:
        st.markdown("**Top 3 suspects — CARE**")
        care_df = pd.DataFrame(
            [
                {
                    "#": row["worst_case_rank"],
                    "Service": row["service"],
                    "Score": f"{row['score']:.4f}",
                }
                for row in care_top3
            ]
        )
        _render_clean_table(care_df, right_align_cols={"#", "Score"})

    k1, k2, k3 = st.columns(3)
    k1.metric("Total requests (traces)", overview["total_traces"])
    k2.metric("Flagged requests", overview["flagged_traces"])
    k3.metric("Strongly abnormal requests", strongly_abnormal_count)

    with st.expander("Show details (evidence chart, sample requests, and raw severity numbers)", expanded=False):
        top_link = overview["top_anomalous_link"]
        link_text = (
            f"{top_link['source']} → {top_link['target']} ({top_link['max_severity']:.2f})"
            if top_link
            else "none"
        )
        shifted_plain = format_plain_metric_list(overview["dominant_metrics"])
        shifted_list = (
            ", ".join(shifted_plain)
            if shifted_plain
            else "none above threshold"
        )
        st.markdown(
            f"- **Most shifted measurements:** {shifted_list}\n"
            f"- **Peak trace severity (historical uninjection baseline, before log compression):** `{overview['max_severity']:,}` (median `{overview['median_severity']}`, 90th pct `{overview['p90_severity']}`)\n"
            f"- **Peak call-link severity (current incident window baseline):** `{link_text}`"
        )

        bin_labels = [f"{i/10:.1f}–{(i+1)/10:.1f}" for i in range(10)]
        hist_df = pd.DataFrame({"Evidence bin": bin_labels, "Requests": hist_bins})
        hist_chart = (
            alt.Chart(hist_df)
            .mark_bar(color="#0F766E", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Evidence bin:N", sort=bin_labels, title="Abnormality evidence score (0 = normal, 1 = strong anomaly)"),
                y=alt.Y("Requests:Q", title="Request count"),
                tooltip=["Evidence bin", "Requests"],
            )
            .properties(height=220)
        )
        st.altair_chart(hist_chart, width="stretch")

        sample_df = pd.DataFrame(cond_data["trace_samples"]).rename(
            columns={
                "trace_label": "Request",
                "hop_count": "Service hops",
                "input_label": "Input label",
                "mean_severity": "Raw trace severity",
                "evidence_score": "Evidence (0-1)",
                "soft_weight": "Soft-CARE weight",
                "top_edge": "Most abnormal link",
            }
        )
        st.dataframe(sample_df, hide_index=True, width="stretch")

    _render_ai_explainer_section(incident_id, cond_data)


def _render_ai_explainer_section(incident_id: str, cond_data: dict[str, Any]) -> None:
    """Blinded Part 8 AI explainer panel with Inspect prompt toggle and Approve/Reject log."""
    st.divider()
    st.subheader("AI Incident Explainer (read-only)")
    evidence_all = _cached_suspect_evidence()
    cond_id = str(cond_data["condition_id"])
    ev_entry = evidence_all.get(incident_id, {}).get(cond_id)
    if ev_entry is None:
        st.info("Per-suspect evidence summary not exported yet.")
        return

    has_key = load_api_key_from_env() is not None
    mode_options = ["Fake / offline tester (not a real model)"]
    if has_key:
        mode_options.append("Live Gemini (gemini-3.5-flash-lite)")

    selected_mode = st.radio("Explainer mode", mode_options, horizontal=True, key="explainer_mode")
    use_live = selected_mode.startswith("Live Gemini") and has_key
    allow_live_confirmed = False
    if use_live:
        allow_live_confirmed = st.checkbox(
            "Confirm live Gemini API call using GEMINI_API_KEY from .env",
            value=False,
            key="explainer_confirm_live",
        )

    state_key = f"explainer_result_{incident_id}_{cond_id}"
    if st.button("Generate explanation", key=f"gen_exp_{incident_id}_{cond_id}"):
        ctx = build_explainer_context(incident_id, cond_id, ev_entry, include_runbook_notes=True)
        if use_live and allow_live_confirmed:
            res = run_gemini_explainer(ctx, allow_live_api=True)
        else:
            res = run_fake_explainer(ctx)
        audit = audit_explanation(res["prompt"], res["explanation"], ctx)
        st.session_state[state_key] = {"ctx": ctx, "result": res, "audit": audit}

    bundle = st.session_state.get(state_key)
    if bundle is not None:
        res = bundle["result"]
        audit = bundle["audit"]
        if res["is_fake_or_offline"]:
            st.warning(
                "Offline / fake test answer (not a real model — excluded from the 20 evaluation scores)."
            )
        st.markdown(res["explanation"])
        if audit.passed:
            st.caption("Automated audit: PASS (0 unsupported claims, 0 blinding leaks).")
        else:
            st.error(
                f"Automated audit flagged issues: unsupported={audit.unsupported_claims}, "
                f"overclaims={audit.overclaims}, missing={audit.missing_caveats}"
            )

        with st.expander("Inspect text sent to the model", expanded=False):
            st.code(res["prompt"], language="text")

        local_log_enabled = _is_local_action_logging_enabled()
        decision_key = f"action_decision_{incident_id}_{cond_id}"
        if local_log_enabled:
            st.markdown("**Operator decision on suggested checks (writes locally only; changes no system):**")
        else:
            st.markdown(
                "**Operator decision on suggested checks (session-only preview; nothing is saved and no system changes):**"
            )
        b_app, b_rej = st.columns([1, 1])
        with b_app:
            if st.button("Approve", key=f"approve_{incident_id}_{cond_id}"):
                if local_log_enabled:
                    log_action_decision(
                        ACTION_DECISIONS_LOG_PATH,
                        incident_id,
                        cond_id,
                        "Approve",
                        res["model"],
                        res["explanation"],
                    )
                    st.session_state[decision_key] = "local:Approve"
                else:
                    st.session_state[decision_key] = "session:Approve"
        with b_rej:
            if st.button("Reject", key=f"reject_{incident_id}_{cond_id}"):
                if local_log_enabled:
                    log_action_decision(
                        ACTION_DECISIONS_LOG_PATH,
                        incident_id,
                        cond_id,
                        "Reject",
                        res["model"],
                        res["explanation"],
                    )
                    st.session_state[decision_key] = "local:Reject"
                else:
                    st.session_state[decision_key] = "session:Reject"

        recorded_state = st.session_state.get(decision_key)
        if recorded_state:
            mode_tag, choice = recorded_state.split(":", 1)
            if mode_tag == "local":
                st.success(f"Logged {choice} for {incident_id} to {ACTION_DECISIONS_LOG_PATH}.")
            else:
                st.info(
                    f"Previewed {choice} for {incident_id} in this browser session only. "
                    "Nothing is saved to disk or applied to any system."
                )


def _render_service_map_screen(
    cond_data: dict[str, Any],
    revealed_roots: set[str],
) -> None:
    """Screen 2: Focused top-5 suspects and strongest links without scrolling."""
    _render_provenance_banner(cond_data)
    c1, c2 = st.columns([2, 1])
    with c1:
        view_mode = st.radio(
            "Map scope",
            ["Top 5 suspects and strongest links (default)", "Show all services"],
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

    graph_data = cond_data["graph"]
    nodes, edges = select_focused_graph_elements(
        graph_data["nodes"],
        graph_data["edges"],
        focus_roots=revealed_roots,
        show_all=show_all,
        top_n_suspects=5,
        max_edges=12,
        active_method=active_key,
    )

    st.caption(
        f"Showing {len(nodes)} of {len(graph_data['nodes'])} services and "
        f"{len(edges)} of {len(graph_data['edges'])} call links. "
        "Teal = top 3 suspect | Amber = rank 4–5 | Slate = other service"
        + (" | Red = revealed root cause" if revealed_roots else "")
    )
    svg_height = 460 if show_all else 360
    svg_width = 880 if show_all else 800
    svg_html = build_service_map_svg(
        nodes=nodes,
        edges=edges,
        active_method=active_key,
        revealed_roots=revealed_roots,
        width=svg_width,
        height=svg_height,
    )
    frame_height = svg_height + 16
    st.iframe(
        f'<html><body style="margin:0;padding:0;height:{svg_height}px;overflow:hidden;background:#F8FAFC;">{svg_html}</body></html>',
        height=frame_height,
    )

    with st.expander("Show details (call link weights and call counts)", expanded=False):
        edge_df = pd.DataFrame(edges).rename(
            columns={
                "source": "Caller",
                "target": "Callee",
                "raw_calls": "Calls",
                "care_abn_weight": "CARE abnormal weight",
                "soft_abn_weight": "Soft-CARE abnormal weight",
                "care_norm_weight": "CARE normal weight",
                "soft_norm_weight": "Soft-CARE normal weight",
                "max_severity": "Peak link severity",
            }
        )
        st.dataframe(edge_df, hide_index=True, width="stretch")


def _render_ranking_screen(
    cond_data: dict[str, Any],
    revealed_roots: set[str],
) -> None:
    """Screen 3: Side-by-side top-10 (by default) CARE and Soft-CARE rankings."""
    _render_provenance_banner(cond_data)
    show_all_ranks = st.checkbox("Show all services", value=False, key="ranking_show_all")

    care_rows = cond_data["ranking_care"]
    soft_rows = cond_data["ranking_soft_care"]
    if not show_all_ranks:
        care_rows = care_rows[:10]
        soft_rows = soft_rows[:10]

    st.caption(
        "Showing top 10 suspects by default (use Show all services to expand). "
        "Open Show details below for algorithm settings, weighted coverage counts, and PageRank importance."
    )

    care_df = pd.DataFrame(
        [
            {
                "#": row["worst_case_rank"],
                "Service": f"* {row['service']}" if row["service"] in revealed_roots else row["service"],
                "Score": f"{row['score']:.4f}",
            }
            for row in care_rows
        ]
    )
    soft_df = pd.DataFrame(
        [
            {
                "#": row["worst_case_rank"],
                "Move": row["rank_change_vs_care"],
                "Service": f"* {row['service']}" if row["service"] in revealed_roots else row["service"],
                "Score": f"{row['score']:.4f}",
            }
            for row in soft_rows
        ]
    )

    col_left, col_right = st.columns([1.0, 1.25])
    with col_left:
        st.subheader("CARE")
        _render_clean_table(care_df, right_align_cols={"#", "Score"})
    with col_right:
        st.subheader("Soft-CARE")
        _render_clean_table(soft_df, right_align_cols={"#", "Score"})

    with st.expander("Show details (Soft-CARE settings, Oef/Onf/Oep/Onp, and PageRank importance)", expanded=False):
        st.markdown(
            "- **Frozen Soft-CARE settings:** `blend = 0.25`, `midpoint = 3.5`, `steepness = 2.0`, "
            "`ranking profile = authors`, `evidence profile = paper`, `full_double_count`.\n"
            "- **CARE baseline:** `blend = 0.0`."
        )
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
    """Screen 4: Held-out evaluation results with What this shows box, percentages, and clean charts."""
    main = heldout_summary["single_root_main"]
    by_noise = main["by_noise"]
    r1_tests = {
        (row["noise_rate"], row["baseline"]): row
        for row in main["paired_tests_12_holm"]["r1"]
    }
    ov_soft = main["overall_average"]["soft_care_frozen"]["r1"]["mean"] * 100.0
    ov_care = main["overall_average"]["care_blend_0"]["r1"]["mean"] * 100.0
    ov_diff = main["overall_paired_differences"]["r1"]["care_blend_0"]
    det_res = heldout_summary["real_detector"]["results"]
    auth_r1_vals = [
        res["single_root"]["r1"] * 100.0 for res in det_res.get("authors", {}).values()
    ]
    paper_r1_vals = [
        res["single_root"]["r1"] * 100.0 for res in det_res.get("paper", {}).values()
    ]
    all_real_r1 = auth_r1_vals + paper_r1_vals
    real_min = min(all_real_r1) if all_real_r1 else 0.0
    real_max = max(all_real_r1) if all_real_r1 else 0.0

    r1_0_soft = by_noise["0.00"]["soft_care_frozen"]["r1"]["mean"] * 100.0
    r1_0_care = by_noise["0.00"]["care_blend_0"]["r1"]["mean"] * 100.0
    r1_5_soft = by_noise["0.05"]["soft_care_frozen"]["r1"]["mean"] * 100.0
    r1_5_care = by_noise["0.05"]["care_blend_0"]["r1"]["mean"] * 100.0
    r1_10_soft = by_noise["0.10"]["soft_care_frozen"]["r1"]["mean"] * 100.0
    r1_10_care = by_noise["0.10"]["care_blend_0"]["r1"]["mean"] * 100.0
    r1_20_soft = by_noise["0.20"]["soft_care_frozen"]["r1"]["mean"] * 100.0
    r1_20_care = by_noise["0.20"]["care_blend_0"]["r1"]["mean"] * 100.0
    r1_30_soft = by_noise["0.30"]["soft_care_frozen"]["r1"]["mean"] * 100.0
    r1_30_care = by_noise["0.30"]["care_blend_0"]["r1"]["mean"] * 100.0
    p10 = r1_tests[("0.10", "care_blend_0")]["holm_p_value"]
    p20 = r1_tests[("0.20", "care_blend_0")]["holm_p_value"]
    p30 = r1_tests[("0.30", "care_blend_0")]["holm_p_value"]

    posthoc_paper = _cached_optional_json(str(POSTHOC_PAPER_RESULTS_PATH))
    stage4_summary = _cached_optional_json(str(STAGE4_SUMMARY_PATH))
    stage4_inv = _cached_optional_json(str(STAGE4_INVESTIGATION_PATH))

    paper_bullet = ""
    if posthoc_paper:
        p_sr = posthoc_paper["single_root_main"]
        p_soft = p_sr["overall_avg"]["soft_care_frozen"]["r1"]["mean"] * 100.0
        p_care = p_sr["overall_avg"]["care_blend_0"]["r1"]["mean"] * 100.0
        p_diff = p_sr["overall_paired_by_metric"]["r1"]["care_blend_0"]
        p_0_soft = p_sr["by_noise"]["0.00"]["soft_care_frozen"]["r1"]["mean"] * 100.0
        p_0_care = p_sr["by_noise"]["0.00"]["care_blend_0"]["r1"]["mean"] * 100.0
        p_30_soft = p_sr["by_noise"]["0.30"]["soft_care_frozen"]["r1"]["mean"] * 100.0
        p_30_care = p_sr["by_noise"]["0.30"]["care_blend_0"]["r1"]["mean"] * 100.0
        paper_real_methods = posthoc_paper["real_detector"]["paper"]["methods"]
        paper_real_vals = [
            paper_real_methods[m]["single_root"]["r1"] * 100.0
            for m in ("plain_sbfl", "care_blend_0", "soft_care_frozen")
        ]
        paper_sev_r1 = p_sr["overall_avg"]["severity_only"]["r1"]["mean"] * 100.0
        paper_bullet = (
            f"<li><strong>Post-hoc rerun under our reading of the paper profile:</strong> Soft-CARE did "
            f"<strong>worse</strong> than CARE on average ({p_soft:.1f}% vs {p_care:.1f}% six-level R@1, "
            f"{p_diff['mean_difference']*100:+.1f} percentage points, raw p={p_diff['p_value']:.4f}; "
            f"{p_0_soft:.1f}% vs {p_0_care:.1f}% at 0% noise, {p_30_soft:.1f}% vs {p_30_care:.1f}% at 30% noise).</li>"
        )
        paper_real_text = (
            f"; under our reading of the paper profile, label-based methods score {min(paper_real_vals):.1f}% to "
            f"{max(paper_real_vals):.1f}% while Severity only (ignoring labels) scores {paper_sev_r1:.1f}%"
        )
    else:
        paper_real_text = ""

    auth_sev_r1 = main["overall_average"]["severity_only"]["r1"]["mean"] * 100.0
    if stage4_summary and stage4_inv:
        s4_a = stage4_summary["summaries"]["care_authors_ochiai"]["single_root"]["worst_case"]["observable_only"]["recall_at_1"] * 100.0
        s4_p = stage4_summary["summaries"]["care_paper_ochiai"]["single_root"]["worst_case"]["observable_only"]["recall_at_1"] * 100.0
        inv_a = stage4_inv["summaries"]["diagnostic_authors_dataset_label"]["single_root"]["worst_case"]["observable_only"]["recall_at_1"] * 100.0
        inv_p = stage4_inv["summaries"]["diagnostic_paper_dataset_label"]["single_root"]["worst_case"]["observable_only"]["recall_at_1"] * 100.0
        stage1_repro_text = (
            f"Stage 1 <strong>does not reproduce the authors' results</strong> (we have not yet been able to access "
            f"the authors' archived Stage 1 files, so they are not compared): end-to-end on 188 observable cases, CARE reaches {s4_a:.1f}% (authors) and "
            f"{s4_p:.1f}% (paper reading) R@1 vs {inv_a:.1f}% and {inv_p:.1f}% when given dataset_label. "
        )
    else:
        stage1_repro_text = (
            "Stage 1 does not reproduce the authors' results "
            "(we have not yet been able to access the authors' archived Stage 1 files, so they are not compared). "
        )

    st.markdown(
        f"""
        <div class="calm-card">
          <h4 style="margin-top:0;margin-bottom:8px;color:#0F172A;">What this shows (140 held-out cases)</h4>
          <ul style="margin-bottom:0;padding-left:20px;">
            <li><strong>Primary single-root R@1 (authors profile, Soft-CARE vs CARE):</strong> Equal at 0% noise ({r1_0_soft:.1f}% vs {r1_0_care:.1f}%), slightly lower for Soft-CARE at 5–10% ({r1_5_soft:.1f}% vs {r1_5_care:.1f}% at 5%; {r1_10_soft:.1f}% vs {r1_10_care:.1f}% at 10%, Holm p={p10:.3f}), and higher at 20–30% ({r1_20_soft:.1f}% vs {r1_20_care:.1f}% at 20%, Holm p={p20:.3f}; {r1_30_soft:.1f}% vs {r1_30_care:.1f}% at 30%, <strong>statistically significant</strong>, Holm p={p30:.4f}).</li>
            <li><strong>Overall six-level average (authors profile):</strong> {ov_soft:.1f}% vs {ov_care:.1f}% ({ov_diff['mean_difference']*100:+.1f} percentage points, raw p={ov_diff['p_value']:.3f}) — Soft-CARE shows <strong>no significant average gain</strong>.</li>
            {paper_bullet}
            <li><strong>Stage 1 reproduction and real-detector runs:</strong> {stage1_repro_text}On the 132 held-out single-root cases, label-based methods with real Stage 1 labels score {real_min:.1f}% to {real_max:.1f}% R@1 (authors; Severity only ignoring labels scores {auth_sev_r1:.1f}%){paper_real_text}.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="provenance-bar"><strong>Counting rule:</strong> '
        "Noisy label curves average 5 random seeds (101, 202, 303, 404, 505) per noise level. "
        "Recall@K covers all 132 single-root cases (one unobservable case counts as a miss); "
        "MAR (lower is better) averages over the 131 observable cases.</div>",
        unsafe_allow_html=True,
    )

    st.subheader("Primary result: Single-root R@1 (%) — Soft-CARE vs CARE (95% bootstrap CIs)")
    primary_df = build_primary_r1_dataframe(heldout_summary)
    color_scale = alt.Scale(
        domain=["CARE", "Soft-CARE"],
        range=["#64748B", "#0F766E"],
    )
    band = (
        alt.Chart(primary_df)
        .mark_errorband()
        .encode(
            x=alt.X("noise_pct:Q", title="Added label errors (%)"),
            y=alt.Y("ci_low_pct:Q", title="Recall@1 (%)", scale=alt.Scale(domain=[0, 100])),
            y2="ci_high_pct:Q",
            color=alt.Color("method:N", scale=color_scale, title="Method", legend=alt.Legend(orient="bottom")),
        )
    )
    line = (
        alt.Chart(primary_df)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x="noise_pct:Q",
            y="r1_pct:Q",
            color=alt.Color("method:N", scale=color_scale, title="Method", legend=alt.Legend(orient="bottom")),
            tooltip=[
                alt.Tooltip("noise_label:N", title="Noise"),
                alt.Tooltip("method:N", title="Method"),
                alt.Tooltip("r1_pct:Q", title="R@1 (%)", format=".1f"),
                alt.Tooltip("holm_p_vs_care:Q", title="Holm p", format=".5f"),
            ],
        )
    )
    st.altair_chart((band + line).properties(height=300), width="stretch")

    st.subheader("Noise curves across all 5 methods")
    metric_choice = st.radio(
        "Metric",
        ["R@1 (%)", "R@3 (%)", "R@5 (%)", "MAR (lower is better)"],
        horizontal=True,
        key="results_metric_choice",
    )
    curves_df = build_all_methods_curve_dataframe(heldout_summary)
    all_scale = alt.Scale(
        domain=["Soft-CARE", "CARE", "Plain SBFL", "Severity only", "Severity-once ablation"],
        range=["#0F766E", "#475569", "#94A3B8", "#D97706", "#2563EB"],
    )
    y_encoding = (
        alt.Y(f"{metric_choice}:Q", title=metric_choice, scale=alt.Scale(domain=[0, 100]))
        if metric_choice != "MAR (lower is better)"
        else alt.Y(f"{metric_choice}:Q", title="MAR (lower is better)")
    )
    curve_chart = (
        alt.Chart(curves_df)
        .mark_line(point=True, strokeWidth=2.2)
        .encode(
            x=alt.X("noise_pct:Q", title="Added label errors (%)"),
            y=y_encoding,
            color=alt.Color("method:N", scale=all_scale, title="Method", legend=alt.Legend(orient="bottom")),
            tooltip=["noise_pct", "method", alt.Tooltip(f"{metric_choice}:Q", format=".2f")],
        )
        .properties(height=300)
    )
    st.altair_chart(curve_chart, width="stretch")

    st.subheader("Subgroup breakdowns (average R@1 across 6 noise levels)")
    three_scale = alt.Scale(
        domain=["Plain SBFL", "CARE", "Soft-CARE"],
        range=["#94A3B8", "#475569", "#0F766E"],
    )

    st.markdown("**By fault type**")
    ft_df = build_subgroup_dataframe(heldout_summary, "by_fault_type")
    ft_chart = (
        alt.Chart(ft_df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("subgroup:N", title="Fault type", axis=alt.Axis(labelAngle=0, labelLimit=240)),
            xOffset=alt.XOffset("method:N", sort=["Plain SBFL", "CARE", "Soft-CARE"]),
            y=alt.Y("R@1 (%):Q", title="Average R@1 (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("method:N", scale=three_scale, title="Method", legend=alt.Legend(orient="bottom")),
            tooltip=["subgroup", "method", alt.Tooltip("R@1 (%):Q", format=".1f"), alt.Tooltip("MAR (lower is better):Q", format=".2f")],
        )
        .properties(height=270)
    )
    st.altair_chart(ft_chart, width="stretch")

    st.markdown("**By category**")
    cat_df = build_subgroup_dataframe(heldout_summary, "by_category")
    cat_chart = (
        alt.Chart(cat_df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("subgroup:N", title="Benchmark category", axis=alt.Axis(labelAngle=0, labelLimit=240)),
            xOffset=alt.XOffset("method:N", sort=["Plain SBFL", "CARE", "Soft-CARE"]),
            y=alt.Y("R@1 (%):Q", title="Average R@1 (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("method:N", scale=three_scale, title="Method", legend=alt.Legend(orient="bottom")),
            tooltip=["subgroup", "method", alt.Tooltip("R@1 (%):Q", format=".1f"), alt.Tooltip("MAR (lower is better):Q", format=".2f")],
        )
        .properties(height=270)
    )
    st.altair_chart(cat_chart, width="stretch")

    tab_dbl, tab_det = st.tabs(["Double-root (8 cases)", "Real Stage 1 detector"])
    with tab_dbl:
        dbl_avg = heldout_summary["double_root"]["overall_average"]
        st.info(
            f"Note: There are only {heldout_summary['counts']['double_root']} double-root cases (small sample). "
            f"On these 8 cases, Severity only scores highest "
            f"({dbl_avg['severity_only']['r1']*100:.1f}% average Any R@1 vs "
            f"{dbl_avg['soft_care_frozen']['r1']*100:.1f}% Soft-CARE and "
            f"{dbl_avg['care_blend_0']['r1']*100:.1f}% CARE)."
        )
        dbl_df = build_double_root_dataframe(heldout_summary)
        dbl_chart = (
            alt.Chart(dbl_df)
            .mark_line(point=True, strokeWidth=2)
            .encode(
                x=alt.X("noise_pct:Q", title="Added label errors (%)"),
                y=alt.Y("Any R@1 (%):Q", title="Any-root R@1 (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("method:N", scale=all_scale, title="Method", legend=alt.Legend(orient="bottom")),
                tooltip=["noise_pct", "method", alt.Tooltip("Any R@1 (%):Q", format=".1f"), alt.Tooltip("Both FR@2 (%):Q", format=".1f")],
            )
            .properties(height=280)
        )
        st.altair_chart(dbl_chart, width="stretch")
    with tab_det:
        det_stats_df, det_rca_df = build_real_detector_dataframe(heldout_summary)
        st.markdown("**Stage 1 detector quality on 140 held-out cases**")
        _render_clean_table(
            det_stats_df,
            right_align_cols={"Precision (%)", "Recall (%)", "Flagged traces (%)", "Fallback (%)", "All-flagged cases"},
        )
        st.markdown("**Downstream localization using real Stage 1 detector labels (MAR: lower is better)**")
        single_rca_df = det_rca_df[
            ["Detector", "Method", "Single R@1 (%)", "Single R@3 (%)", "Single R@5 (%)", "Single MAR (lower is better)"]
        ].rename(
            columns={
                "Single R@1 (%)": "R@1%",
                "Single R@3 (%)": "R@3%",
                "Single R@5 (%)": "R@5%",
                "Single MAR (lower is better)": "MAR ↓",
            }
        )
        st.caption("Single-root (132 cases; 131 observable for MAR)")
        _render_clean_table(single_rca_df, right_align_cols={"R@1%", "R@3%", "R@5%", "MAR ↓"})

        double_rca_df = det_rca_df[
            ["Detector", "Method", "Double R@1 (%)", "Double MAR (lower is better)"]
        ].rename(
            columns={
                "Double R@1 (%)": "Any R@1%",
                "Double MAR (lower is better)": "MAR ↓",
            }
        )
        st.caption("Double-root (8 cases)")
        _render_clean_table(double_rca_df, right_align_cols={"Any R@1%", "MAR ↓"})


def main() -> None:
    """Entry point for the read-only Soft-CARE Streamlit dashboard."""
    st.set_page_config(page_title="Soft-CARE Incident Explorer", layout="wide")
    _apply_calm_theme()

    st.title("Soft-CARE Root-Cause Explorer")
    st.caption(
        "Academic, non-commercial research demo — read-only view of pre-exported held-out TrainTicket incidents and "
        "evaluation summaries. Root causes stay blinded until Reveal."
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
    cond_ids = [c["condition_id"] for c in conditions]
    default_cond_idx = cond_ids.index(index_data.get("default_condition_id", "clean_0"))

    with st.sidebar:
        st.header("Incident Controls")
        selected_incident_id = st.selectbox("Anonymous incident ID", incident_ids, index=0)
        selected_cond_id = st.selectbox(
            "Label / noise condition",
            cond_ids,
            index=default_cond_idx,
            format_func=lambda cid: CONDITION_SELECT_LABELS.get(cid, cid),
        )
        st.caption(
            "Defaults to 0% added errors. Per-incident views use 1 test run; "
            "the Results tab averages 5 runs."
        )
        st.divider()
        st.caption(
            "Academic, non-commercial demo using derived summaries from the TraceRCA benchmark "
            "(Li et al., IEEE/ACM IWQoS 2021), CARE (Panahandeh et al., IEEE TSE 2026), and "
            "Zenodo dataset mirror 20416438."
        )

    incident_payload = _cached_incident(selected_incident_id)
    cond_data = normalize_incident_condition_for_display(
        incident_payload["conditions"][selected_cond_id]
    )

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

    st.divider()
    st.caption(
        "Academic, non-commercial demo only. Built on derived outputs from: "
        "(1) Z. Li et al., 'Practical Root Cause Localization for Microservice Systems via Trace Analysis,' "
        "IEEE/ACM IWQoS 2021 (doi: 10.1109/IWQOS52092.2021.9521340); "
        "(2) M. Panahandeh, N. Ezzati-Jivan, A. Hamou-Lhadj, and J. Miller, "
        "'CARE: Context Aware Root Cause Identification Using Distributed Traces and Profiling Metrics,' "
        "IEEE Transactions on Software Engineering, vol. 52, no. 2, pp. 691–715, Feb. 2026 "
        "(doi: 10.1109/TSE.2025.3645143); and "
        "(3) Panahandeh (2026), 'CARE Experimental Dataset Mirror,' Zenodo record 20416438 "
        "(https://zenodo.org/records/20416438)."
    )


if __name__ == "__main__":
    main()
