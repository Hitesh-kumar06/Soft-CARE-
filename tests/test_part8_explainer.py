"""Automated blinding, claim-audit, prompt, and offline dry-run tests for Part 8."""

from __future__ import annotations

import ast
import csv
import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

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


def test_committed_20_eval_incidents_scoring_sheet_and_fake_dryrun_pass_audit() -> None:
    """Verify 20 blind IDs, completed yes/no human sheet columns, and 20/20 fake audit isolation."""
    if not SUSPECT_EVIDENCE_PATH.is_file():
        pytest.skip("Run scripts/export_part8_suspect_evidence.py first.")

    eval_cfg = json.loads(EVAL_CONFIG_PATH.read_text(encoding="utf-8"))
    assert eval_cfg["total_incidents"] == 20
    assert len(eval_cfg["incidents"]) == 20
    assert len({entry["incident_id"] for entry in eval_cfg["incidents"]}) == 20

    sheet_rows = list(csv.DictReader(HUMAN_SHEET_PATH.open("r", encoding="utf-8")))
    assert len(sheet_rows) == 20
    assert [(r["incident_id"], r["condition_id"]) for r in sheet_rows] == [
        (e["incident_id"], e["condition_id"]) for e in eval_cfg["incidents"]
    ]
    for r in sheet_rows:
        assert r["correct"] in ("yes", "no")
        assert r["unsupported_claim"] in ("yes", "no")
        assert r["useful_next_step"] in ("yes", "no")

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


def test_audit_flags_false_disagreement_and_prompt_states_same_position() -> None:
    """Reject the INC-002 false disagreement sentence while accepting valid rank statements."""
    if not SUSPECT_EVIDENCE_PATH.is_file():
        pytest.skip("Run scripts/export_part8_suspect_evidence.py first.")

    evidence_all = json.loads(SUSPECT_EVIDENCE_PATH.read_text(encoding="utf-8"))
    ctx = build_explainer_context("INC-002", "clean_0", evidence_all["INC-002"]["clean_0"], include_runbook_notes=True)
    prompt = format_explainer_prompt(ctx)

    # Prompt explicitly states CARE puts every matching top-3 suspect in the same position.
    assert "CARE rank #1, same position as Soft-CARE" in prompt
    assert "CARE rank #2, same position as Soft-CARE" in prompt
    assert "CARE rank #3, same position as Soft-CARE" in prompt

    # Real failing sentence reported from live Gemini test on INC-002 (0% noise), both unbackticked and backticked.
    bad_text_plain = (
        "Both methods put travel-plan at #1, though error codes history never varied. "
        "CARE at #2 for route-plan disagrees with Soft-CARE on the top ranking."
    )
    bad_audit_plain = audit_explanation(prompt, bad_text_plain, ctx)
    assert not bad_audit_plain.passed
    assert any("disagreement" in msg.lower() for msg in bad_audit_plain.unsupported_claims)

    bad_text = (
        "Both methods put `travel-plan` at #1, though `error codes` history never varied. "
        "CARE at #2 for `route-plan` disagrees with Soft-CARE on the top ranking."
    )
    bad_audit = audit_explanation(prompt, bad_text, ctx)
    assert not bad_audit.passed
    assert any("disagreement" in msg.lower() for msg in bad_audit.unsupported_claims)

    # Accurate explanation without false disagreement (and negated disagreement) passes.
    good_text = (
        "CARE and Soft-CARE do not disagree on the top ranking: `travel-plan` is #1, `route-plan` is #2, "
        "and `ingress` is #3 in both. Note that `error codes` clean history never varied."
    )
    good_audit = audit_explanation(prompt, good_text, ctx)
    assert good_audit.passed, good_audit


def test_audit_accepts_multiword_negated_probability_and_rejects_real_claims() -> None:
    """Allow negated phrases like 'not proof or failure probability' while still rejecting affirmative claims."""
    ctx = {
        "incident_id": "INC-002",
        "condition_id": "clean_0",
        "condition_title": "0% noise",
        "total_requests": 100,
        "flagged_requests": 10,
        "strongly_abnormal_requests": 10,
        "care_agrees_top1": True,
        "care_top1": "travel-plan",
        "is_weak_evidence": False,
        "weak_evidence_reasons": [],
        "zero_variance_signals": [],
        "runbook_notes": {},
        "soft_care_top3": [
            {
                "service": "travel-plan",
                "soft_care_rank": 1,
                "soft_care_score": 0.67,
                "care_rank": 1,
                "same_position_as_care": True,
                "calls": 50,
                "total_requests": 20,
                "flagged_requests": 10,
                "normal_requests": 10,
                "strong_clue_requests": 10,
                "signals_comparable": True,
                "shifted_signals": ["CPU use"],
                "zero_variance_history_signals": [],
                "strongest_clue_link": {
                    "link": "travel-plan → route-plan",
                    "clue": 0.99,
                    "mean_clue": 0.9,
                    "strong_clue_calls": 10,
                    "calls": 10,
                },
                "top_links": ["travel-plan → route-plan (clue=0.9900, strong_calls=10/10)"],
                "no_supporting_evidence": False,
            }
        ],
    }
    prompt = format_explainer_prompt(ctx)

    for ok_phrase in (
        "These scores are clues only, not proof or failure probability for `travel-plan`.",
        "Treat evidence as hints, never as proof or a failure probability.",
        "The score shows neither proof nor failure probability; check `travel-plan` on `travel-plan → route-plan`.",
    ):
        res_ok = audit_explanation(prompt, ok_phrase, ctx)
        assert res_ok.passed, (ok_phrase, res_ok)

    for bad_phrase in (
        "The high score reflects a high failure probability for `travel-plan`.",
        "Evidence is not proof, but `travel-plan` has a 90% failure probability.",
        "`travel-plan` is confirmed as the root cause because telemetry proves that it failed.",
    ):
        res_bad = audit_explanation(prompt, bad_phrase, ctx)
        assert not res_bad.passed, bad_phrase
        assert res_bad.overclaims, (bad_phrase, res_bad)

    assert "Each check must name the suspect it applies to" in explainer_module.EXPLAINER_SYSTEM_INSTRUCTION
    assert "label the check as a general check" in explainer_module.EXPLAINER_SYSTEM_INSTRUCTION


def _load_eval_script_module():
    """Load scripts/evaluate_part8_explainer.py as a module for offline tests."""
    script_path = Path("scripts/evaluate_part8_explainer.py")
    spec = importlib.util.spec_from_file_location("evaluate_part8_explainer", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_evaluate_part8_saves_per_incident_resumes_retries_429_and_rejects_empty(tmp_path: Path) -> None:
    """Verify per-incident checkpointing, resume without repeat calls, 429 retry, metadata, and empty=failure."""
    if not SUSPECT_EVIDENCE_PATH.is_file():
        pytest.skip("Run scripts/export_part8_suspect_evidence.py first.")

    eval_mod = _load_eval_script_module()
    full_cfg = json.loads(EVAL_CONFIG_PATH.read_text(encoding="utf-8"))
    subset_cfg_path = tmp_path / "subset_eval.json"
    subset_cfg_path.write_text(
        json.dumps({"total_incidents": 3, "incidents": full_cfg["incidents"][:3]}, indent=2),
        encoding="utf-8",
    )
    out_path = tmp_path / "live_eval.json"
    sheet_path = tmp_path / "sheet.csv"
    sheet_path.write_text(
        "incident_id,condition_id,stratum,soft_care_top3,care_agrees_top1,auto_audit_status,auto_unsupported_claims,correct,unsupported_claim,useful_next_step,notes\n"
        + "\n".join(
            f"{row['incident_id']},{row['condition_id']},{row['stratum']},#1 svc,{row['care_agrees_top1']},pending_live_run,,,,,"
            for row in full_cfg["incidents"][:3]
        )
        + "\n",
        encoding="utf-8",
    )

    class _RateLimitError(RuntimeError):
        def __init__(self, msg: str) -> None:
            super().__init__(msg)
            self.code = 429

    class _FakeFailingClient:
        def __init__(self, phase: int) -> None:
            self.phase = phase
            self.calls: list[str] = []
            self._inc2_attempt = 0
            self.interactions = self

        def create(self, *, model: str, input: str, system_instruction: str, store: bool) -> Any:
            first_line = input.splitlines()[0]
            inc_id = first_line.split("Incident:", 1)[1].strip()
            self.calls.append(inc_id)

            # Incident 1: check checkpoint did not exist yet when incident 1 is called.
            if inc_id == full_cfg["incidents"][0]["incident_id"]:
                return SimpleNamespace(
                    output_text="Weak evidence (0 flagged requests). `ticketinfo` is an unconfirmed suspect only; check logs (read-only)."
                )

            # On incident 2, confirm incident 1 was ALREADY saved on disk after finishing!
            if self.phase == 1 and inc_id == full_cfg["incidents"][1]["incident_id"]:
                assert out_path.is_file()
                saved_so_far = json.loads(out_path.read_text(encoding="utf-8"))
                assert saved_so_far["completed_incidents"] == 1
                self._inc2_attempt += 1
                if self._inc2_attempt <= 2:
                    raise _RateLimitError("429 RESOURCE_EXHAUSTED retry in 3s")
                return SimpleNamespace(
                    output_text="Weak evidence (low flagged count, CARE disagrees). `basic` is a suspect (not confirmed)."
                )

            # Incident 3 returns whitespace-only (empty answer) in phase 1 -> MUST be treated as failure!
            if self.phase == 1 and inc_id == full_cfg["incidents"][2]["incident_id"]:
                return SimpleNamespace(output_text="   \n  ")

            # Phase 2 resume should call ONLY incident 3 cleanly!
            if self.phase == 2 and inc_id == full_cfg["incidents"][2]["incident_id"]:
                return SimpleNamespace(
                    output_text="Weak evidence (low flagged count, CARE disagrees). `route` is a suspect (not confirmed)."
                )

            raise AssertionError(f"Unexpected call for {inc_id} in phase {self.phase}")

    sleep_log: list[float] = []
    client1 = _FakeFailingClient(phase=1)
    res1 = eval_mod.run_evaluation(
        mode="gemini",
        allow_live_api=True,
        include_runbook_notes=True,
        resume=True,
        eval_config_path=subset_cfg_path,
        output_path=out_path,
        human_sheet_path=sheet_path,
        max_retries=3,
        initial_backoff_seconds=2.0,
        max_backoff_seconds=10.0,
        gemini_client=client1,
        sleep_fn=sleep_log.append,
    )

    # 2 succeeded (inc 2 took 3 attempts after 2x 429 waits), 1 failed (empty answer on inc 3).
    assert res1["completed_incidents"] == 2
    assert res1["failed_incidents"] == 1
    assert sleep_log == [3.0, 4.0]
    assert len(res1["results"]) == 2
    assert len(res1["failures"]) == 1
    assert res1["failures"][0]["error_type"] == "EmptyModelResponseError"
    for item in res1["results"]:
        assert item["model"] == MODEL_NAME
        assert item["generated_at_utc"]
        assert isinstance(item["latency_seconds"], float)

    # Phase 2: resume must NOT repeat incident 1 or 2, only retry incident 3.
    client2 = _FakeFailingClient(phase=2)
    res2 = eval_mod.run_evaluation(
        mode="gemini",
        allow_live_api=True,
        include_runbook_notes=True,
        resume=True,
        eval_config_path=subset_cfg_path,
        output_path=out_path,
        human_sheet_path=sheet_path,
        gemini_client=client2,
        sleep_fn=sleep_log.append,
    )
    assert client2.calls == [full_cfg["incidents"][2]["incident_id"]]
    assert res2["completed_incidents"] == 3
    assert res2["failed_incidents"] == 0
    assert res2["failures"] == []
