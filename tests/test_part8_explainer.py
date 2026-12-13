"""Automated blinding, claim-audit, prompt, and offline dry-run tests for Part 8."""

from __future__ import annotations

import ast
import csv
import inspect
import json
from pathlib import Path

import pytest

import care_rca.explainer as explainer_module
from care_rca.dashboard_data import load_dashboard_index, load_reveal_secret
from care_rca.explainer import (
    MODEL_NAME,
    RUNBOOK_NOTES_BY_SIGNAL,
    assess_weak_evidence,
    audit_explanation,
    build_explainer_context,
    format_explainer_prompt,
    load_api_key_from_env,
    log_action_decision,
    match_runbook_notes_by_signals,
    run_fake_explainer,
    run_gemini_explainer,
)

DASHBOARD_DIR = Path("results/dashboard")
SUSPECT_EVIDENCE_PATH = DASHBOARD_DIR / "suspect_evidence.json"
EVAL_CONFIG_PATH = Path("configs/part8_eval_incidents.json")
HUMAN_SHEET_PATH = Path("results/part8_human_scoring_sheet.csv")


def test_runbook_notes_exist_for_all_six_signals_and_match_by_signal() -> None:
    """Ensure all 6 signal runbook notes exist (with approved disk note) and match purely by signal."""
    expected_signals = {
        "error codes",
        "response latency",
        "CPU use",
        "memory use",
        "disk reads",
        "network traffic",
    }
    assert set(RUNBOOK_NOTES_BY_SIGNAL.keys()) == expected_signals
    assert RUNBOOK_NOTES_BY_SIGNAL["disk reads"] == (
        "Check disk I/O wait, heavy log writing or unexpected file reads; if this signal "
        "never varied in history, treat a high score with caution."
    )
    matched = match_runbook_notes_by_signals(["CPU use", "error codes", "CPU use"])
    assert list(matched.keys()) == ["CPU use", "error codes"]


def test_weak_evidence_score_gap_and_uncomparable_signals_wording() -> None:
    """Score gap < 0.001 triggers weak evidence; 0 flagged or 0 normal says 'could not be compared'."""
    ev_tie = {
        "condition_title": "0% noise",
        "total_requests": 20,
        "flagged_requests": 4,
        "strongly_abnormal_requests": 3,
        "care_top1": "travel",
        "care_agrees_top1": True,
        "soft_care_top3": [
            {
                "service": "travel",
                "soft_care_rank": 1,
                "soft_care_score": 0.4125,
                "care_rank": 1,
                "calls": 20,
                "total_requests": 10,
                "flagged_requests": 4,
                "normal_requests": 0,
                "strong_clue_requests": 3,
                "signals_comparable": False,
                "shifted_signals": [],
                "zero_variance_history_signals": [],
                "strongest_clue_link": {
                    "link": "travel → route",
                    "clue": 0.9123,
                    "mean_clue": 0.6,
                    "strong_clue_calls": 3,
                    "calls": 10,
                },
                "top_links": ["travel → route (clue=0.9123, strong_calls=3/10)"],
            },
            {
                "service": "route",
                "soft_care_rank": 2,
                "soft_care_score": 0.4120,
                "care_rank": 2,
                "calls": 20,
                "total_requests": 10,
                "flagged_requests": 2,
                "normal_requests": 8,
                "strong_clue_requests": 1,
                "signals_comparable": True,
                "shifted_signals": [],
                "zero_variance_history_signals": [],
                "strongest_clue_link": {
                    "link": "travel → route",
                    "clue": 0.9123,
                    "mean_clue": 0.6,
                    "strong_clue_calls": 3,
                    "calls": 10,
                },
                "top_links": ["travel → route (clue=0.9123, strong_calls=3/10)"],
            },
        ],
    }
    reasons = assess_weak_evidence(ev_tie)
    assert any("0.001" in r for r in reasons)

    ctx = build_explainer_context("INC-TEST", "clean_0", ev_tie, include_runbook_notes=True)
    prompt = format_explainer_prompt(ctx)
    fake_out = run_fake_explainer(ctx)["explanation"]

    assert "top two Soft-CARE scores differ by less than 0.001" in prompt
    assert "shifted_signals=[could not be compared (no flagged or no unflagged requests)]" in prompt
    assert "shifted_signals=[none shifted on its links]" in prompt
    assert "shifted signals: could not be compared" in fake_out
    assert "abnormality_clue>=0.7=3/10 requests" in prompt
    assert "strongest_clue_link=[travel → route (clue=0.9123, strong_calls=3/10)]" in prompt

    # Score gap >= 0.001 should NOT trigger the near-tie weak-evidence reason.
    ev_gap_ok = dict(ev_tie)
    ev_gap_ok["soft_care_top3"] = [dict(ev_tie["soft_care_top3"][0]), dict(ev_tie["soft_care_top3"][1])]
    ev_gap_ok["soft_care_top3"][1]["soft_care_score"] = 0.4100
    assert not any("0.001" in r for r in assess_weak_evidence(ev_gap_ok))


def test_audit_allows_negations_and_flags_false_claims_or_leaks() -> None:
    """Auditor accepts 'not confirmed'/'not proof' while rejecting false assertions and hallucinations."""
    ctx = {
        "incident_id": "INC-001",
        "condition_id": "clean_0",
        "condition_title": "0% noise",
        "total_requests": 100,
        "flagged_requests": 0,
        "strongly_abnormal_requests": 2,
        "care_agrees_top1": False,
        "care_top1": "preserve",
        "is_weak_evidence": True,
        "weak_evidence_reasons": ["0 requests flagged", "CARE and Soft-CARE disagree on #1"],
        "zero_variance_signals": ["disk reads"],
        "runbook_notes": {},
        "soft_care_top3": [
            {
                "service": "user",
                "soft_care_rank": 1,
                "soft_care_score": 0.62,
                "care_rank": 2,
                "calls": 15,
                "total_requests": 15,
                "flagged_requests": 0,
                "normal_requests": 15,
                "strong_clue_requests": 2,
                "signals_comparable": False,
                "shifted_signals": [],
                "zero_variance_history_signals": ["disk reads"],
                "strongest_clue_link": {
                    "link": "ingress → user",
                    "clue": 0.85,
                    "mean_clue": 0.4,
                    "strong_clue_calls": 2,
                    "calls": 15,
                },
                "top_links": ["ingress → user (clue=0.8500, strong_calls=2/15)"],
                "no_supporting_evidence": False,
            }
        ],
    }
    prompt = format_explainer_prompt(ctx)

    good = (
        "Evidence is weak (0 flagged requests and methods disagree). Treat `user` (Calls=15) and `preserve` "
        "as unconfirmed suspects (not confirmed, not proof, not a failure probability). "
        "Note that `disk reads` never varied in clean history."
    )
    res_good = audit_explanation(prompt, good, ctx, forbidden_case_ids={"user_abort_1011"})
    assert res_good.passed, res_good

    bad_claim = "The evidence is weak, history never varied, and `user` is confirmed as the root cause; check `ghost-svc` at severity 87,318,409."
    res_bad = audit_explanation(prompt, bad_claim, ctx, forbidden_case_ids={"user_abort_1011"})
    assert not res_bad.passed
    assert res_bad.overclaims
    assert any("ghost-svc" in c for c in res_bad.unsupported_claims)
    assert any("87,318,409" in c for c in res_bad.unsupported_claims)

    leak = "Case user_abort_1011 failed. Evidence is weak and never varied."
    res_leak = audit_explanation(prompt, leak, ctx, forbidden_case_ids={"user_abort_1011"})
    assert not res_leak.passed
    assert res_leak.blinding_violations


def test_prompt_builder_never_accepts_true_answers_and_checks_all_140_x_5_prompts() -> None:
    """Prompt builder takes no true-answer input, and all 140x5 prompts contain zero case IDs/paths."""
    ctx_params = set(inspect.signature(build_explainer_context).parameters.keys())
    prompt_params = set(inspect.signature(format_explainer_prompt).parameters.keys())
    forbidden_param_names = {"true_root_cause", "true_root_causes", "reveal_secret", "reveal_secrets", "case_id"}
    assert not (ctx_params & forbidden_param_names)
    assert not (prompt_params & forbidden_param_names)

    explainer_src = Path(explainer_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(explainer_src)
    names_in_ast = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert "reveal_secrets" not in names_in_ast
    assert "true_root_causes" not in names_in_ast
    assert "reveal_secrets.json" not in explainer_src

    dashboard_src = Path("app/dashboard.py").read_text(encoding="utf-8")
    assert "build_explainer_context(incident_id, cond_id, ev_entry, include_runbook_notes=True)" in dashboard_src

    if not SUSPECT_EVIDENCE_PATH.is_file():
        pytest.skip("Run scripts/export_part8_suspect_evidence.py first.")

    index = load_dashboard_index(DASHBOARD_DIR)
    all_condition_ids = [c["condition_id"] for c in index["conditions"]]
    assert len(all_condition_ids) == 5
    evidence_all = json.loads(SUSPECT_EVIDENCE_PATH.read_text(encoding="utf-8"))
    all_case_ids = {load_reveal_secret(DASHBOARD_DIR, r["incident_id"])["case_id"] for r in index["incidents"]}

    checked_pairs = 0
    for row in index["incidents"]:
        iid = row["incident_id"]
        for cond_id in all_condition_ids:
            ev = evidence_all[iid][cond_id]
            assert "case_id" not in ev and "true_root_causes" not in ev
            ctx = build_explainer_context(iid, cond_id, ev, include_runbook_notes=True)
            assert len(ctx["soft_care_top3"]) <= 3
            for item in ctx["soft_care_top3"]:
                assert item["strong_clue_requests"] <= item["total_requests"]
                if item["calls"] > 0:
                    assert item["strongest_clue_link"] is not None
            prompt = format_explainer_prompt(ctx)

            assert ".pkl" not in prompt.lower()
            assert "ts-" not in prompt.lower()
            for cid in all_case_ids:
                assert cid not in prompt
            # Huge unscaled severity like 87318409 must never enter the model prompt.
            assert "87,318,409" not in prompt and "87318409" not in prompt
            checked_pairs += 1

    assert checked_pairs == 140 * 5


def test_committed_20_eval_incidents_blank_scoring_sheet_and_fake_dryrun_pass_audit() -> None:
    """Verify 20 blind IDs, blank user columns, and 20/20 fake explainer audit passes with runbook notes."""
    if not SUSPECT_EVIDENCE_PATH.is_file():
        pytest.skip("Run scripts/export_part8_suspect_evidence.py first.")

    eval_cfg = json.loads(EVAL_CONFIG_PATH.read_text(encoding="utf-8"))
    assert eval_cfg["total_incidents"] == 20
    assert len(eval_cfg["incidents"]) == 20
    assert len({entry["incident_id"] for entry in eval_cfg["incidents"]}) == 20

    sheet_rows = list(csv.DictReader(HUMAN_SHEET_PATH.open("r", encoding="utf-8")))
    assert len(sheet_rows) == 20
    for r in sheet_rows:
        assert r["correct"] == ""
        assert r["unsupported_claim"] == ""
        assert r["useful_next_step"] == ""
        assert r["notes"] == ""

    evidence_all = json.loads(SUSPECT_EVIDENCE_PATH.read_text(encoding="utf-8"))
    for entry in eval_cfg["incidents"]:
        iid, cid = entry["incident_id"], entry["condition_id"]
        ctx = build_explainer_context(iid, cid, evidence_all[iid][cid], include_runbook_notes=True)
        res = run_fake_explainer(ctx)
        assert res["is_fake_or_offline"] is True
        assert res["excluded_from_scores"] is True
        audit = audit_explanation(res["prompt"], res["explanation"], ctx)
        assert audit.passed, (iid, cid, audit)


def test_live_gemini_guard_env_loader_and_local_decision_log(tmp_path: Path) -> None:
    """Live API calls stay disabled by default; .env reading and Approve/Reject logging stay safe."""
    assert MODEL_NAME == "gemini-3.5-flash-lite"
    env_file = tmp_path / ".env"
    env_file.write_text('GEMINI_API_KEY="test-only-dummy"\n', encoding="utf-8")
    assert load_api_key_from_env(env_file) == "test-only-dummy"

    dummy_ctx = {
        "incident_id": "INC-001",
        "condition_id": "clean_0",
        "condition_title": "0% noise",
        "total_requests": 10,
        "flagged_requests": 2,
        "strongly_abnormal_requests": 2,
        "care_agrees_top1": True,
        "care_top1": "user",
        "is_weak_evidence": False,
        "weak_evidence_reasons": [],
        "zero_variance_signals": [],
        "runbook_notes": {},
        "soft_care_top3": [],
    }
    with pytest.raises(RuntimeError, match="disabled"):
        run_gemini_explainer(dummy_ctx, allow_live_api=False)

    log_file = tmp_path / "decisions.jsonl"
    log_action_decision(log_file, "INC-001", "clean_0", "Approve", "fake", "preview text")
    log_action_decision(log_file, "INC-002", "noise_20", "Reject", "fake", "preview text")
    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert [line["decision"] for line in lines] == ["Approve", "Reject"]
