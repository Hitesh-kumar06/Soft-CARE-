"""Evaluate the Part 8 AI explainer on the 20 committed blind test incidents with resume and retries."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Literal

from care_rca.explainer import (
    MODEL_NAME,
    audit_explanation,
    build_explainer_context,
    is_rate_limit_error,
    run_fake_explainer,
    run_gemini_explainer,
)

EVAL_CONFIG_PATH = Path("configs/part8_eval_incidents.json")
SUSPECT_EVIDENCE_PATH = Path("results/dashboard/suspect_evidence.json")
HUMAN_SCORING_SHEET_PATH = Path("results/part8_human_scoring_sheet.csv")
FAKE_DRYRUN_OUTPUT_PATH = Path("results/part8_fake_dryrun_eval.json")
LIVE_OUTPUT_PATH = Path("results/part8_explainer_live_eval.json")


def _write_json_atomic(target: Path, payload: dict[str, Any]) -> None:
    """Write checkpoint JSON atomically so an interrupted run never corrupts saved answers."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(target)


def _update_human_sheet_audit_columns(
    sheet_path: Path,
    results_by_key: dict[tuple[str, str], dict[str, Any]],
    failures_by_key: dict[tuple[str, str], dict[str, Any]],
) -> None:
    """Fill automated audit columns in the human sheet while keeping human grading columns untouched."""
    if not sheet_path.is_file():
        return
    with sheet_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    for row in rows:
        key = (row["incident_id"], row["condition_id"])
        res = results_by_key.get(key)
        if res is not None and str(res.get("explanation", "")).strip():
            info = res["audit"]
            row["auto_audit_status"] = "PASS" if info["passed"] else "FAIL"
            row["auto_unsupported_claims"] = str(len(info["unsupported_claims"]) + len(info["overclaims"]))
        elif key in failures_by_key:
            row["auto_audit_status"] = "FAILED_CALL"
            row["auto_unsupported_claims"] = ""
    tmp_path = sheet_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(sheet_path)


def _extract_retry_delay_seconds(exc: BaseException, default_delay: float, max_delay: float) -> float:
    """Honor an explicit server retry hint when present, otherwise use bounded backoff."""
    match = re.search(r"retry\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*s", str(exc).lower())
    if match:
        hinted = float(match.group(1))
        return min(max(default_delay, hinted), max_delay)
    return min(default_delay, max_delay)


def _is_finished_record(record: dict[str, Any]) -> bool:
    """Return True only if a saved entry contains a real non-empty answer and model metadata."""
    return (
        bool(str(record.get("explanation", "")).strip())
        and bool(str(record.get("model", "")).strip())
        and bool(record.get("generated_at_utc"))
    )


def _build_checkpoint_payload(
    mode: str,
    eval_config_path: Path,
    planned_keys: list[tuple[str, str]],
    results_by_key: dict[tuple[str, str], dict[str, Any]],
    failures_by_key: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    """Build ordered checkpoint payload preserving valid completed results and failure records."""
    ordered_results = [results_by_key[k] for k in planned_keys if k in results_by_key]
    ordered_failures = [failures_by_key[k] for k in planned_keys if k in failures_by_key]
    is_fake = mode == "fake"
    return {
        "mode": "fake_offline_dryrun" if is_fake else MODEL_NAME,
        "excluded_from_scores": is_fake,
        "eval_config": str(eval_config_path),
        "total_incidents": len(planned_keys),
        "completed_incidents": len(ordered_results),
        "failed_incidents": len(ordered_failures),
        "audit_pass_count": sum(1 for r in ordered_results if r["audit"]["passed"]),
        "last_updated_utc": datetime.now(timezone.utc).isoformat(),
        "results": ordered_results,
        "failures": ordered_failures,
    }


def _call_with_rate_limit_retries(
    invoke_fn: Callable[[], dict[str, Any]],
    max_retries: int,
    initial_backoff_seconds: float,
    max_backoff_seconds: float,
    sleep_fn: Callable[[float], None],
    label: str,
    attempts_tracker: list[int] | None = None,
) -> tuple[dict[str, Any], int]:
    """Call explainer with exponential backoff on rate-limit errors; empty answers fail cleanly."""
    attempt = 0
    backoff = initial_backoff_seconds
    while True:
        if attempts_tracker is not None:
            attempts_tracker[0] = attempt + 1
        try:
            output = invoke_fn()
            if not str(output.get("explanation", "")).strip():
                raise RuntimeError(f"Empty explanation returned for {label}.")
            return output, attempt + 1
        except Exception as exc:
            if is_rate_limit_error(exc) and attempt < max_retries:
                wait_seconds = _extract_retry_delay_seconds(exc, backoff, max_backoff_seconds)
                print(
                    f"  Rate-limit hit on {label} (attempt {attempt + 1}/{max_retries + 1}); "
                    f"waiting {wait_seconds:.1f}s before retry...",
                    flush=True,
                )
                sleep_fn(wait_seconds)
                attempt += 1
                backoff = min(backoff * 2.0, max_backoff_seconds)
                continue
            raise


def run_evaluation(
    mode: Literal["fake", "gemini"],
    allow_live_api: bool = False,
    include_runbook_notes: bool = True,
    resume: bool = True,
    eval_config_path: Path = EVAL_CONFIG_PATH,
    suspect_evidence_path: Path = SUSPECT_EVIDENCE_PATH,
    output_path: Path | None = None,
    human_sheet_path: Path | None = HUMAN_SCORING_SHEET_PATH,
    max_retries: int = 5,
    initial_backoff_seconds: float = 5.0,
    max_backoff_seconds: float = 60.0,
    gemini_client: Any | None = None,
    api_key: str | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Evaluate all 20 incidents with per-incident checkpointing, resume, and rate-limit retries."""
    if mode == "gemini" and not allow_live_api:
        raise RuntimeError(
            "Pass --allow-live-api only after runbook notes are approved and GEMINI_API_KEY is in .env."
        )

    target_path = output_path or (FAKE_DRYRUN_OUTPUT_PATH if mode == "fake" else LIVE_OUTPUT_PATH)
    eval_cfg = json.loads(eval_config_path.read_text(encoding="utf-8"))
    evidence_all = json.loads(suspect_evidence_path.read_text(encoding="utf-8"))

    results_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    failures_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    planned_keys = [(entry["incident_id"], entry["condition_id"]) for entry in eval_cfg["incidents"]]

    if resume and target_path.is_file():
        prior = json.loads(target_path.read_text(encoding="utf-8"))
        for rec in prior.get("results", []):
            key = (str(rec.get("incident_id")), str(rec.get("condition_id")))
            if _is_finished_record(rec):
                results_by_key[key] = rec
            else:
                # Never treat an empty or incomplete saved entry as a finished result.
                failures_by_key[key] = {
                    "incident_id": key[0],
                    "condition_id": key[1],
                    "stratum": rec.get("stratum", ""),
                    "model": rec.get("model", MODEL_NAME),
                    "generated_at_utc": rec.get("generated_at_utc", datetime.now(timezone.utc).isoformat()),
                    "latency_seconds": rec.get("latency_seconds", 0.0),
                    "error_type": "EmptySavedResponse",
                    "error_message": "Previous checkpoint entry had empty explanation; retrying.",
                    "attempts": int(rec.get("attempts", 1)),
                }
        for fail_rec in prior.get("failures", []):
            key = (str(fail_rec.get("incident_id")), str(fail_rec.get("condition_id")))
            if key not in results_by_key:
                failures_by_key[key] = fail_rec

    total_count = len(eval_cfg["incidents"])
    for idx, entry in enumerate(eval_cfg["incidents"], start=1):
        iid = entry["incident_id"]
        cid = entry["condition_id"]
        key = (iid, cid)

        if key in results_by_key:
            cached = results_by_key[key]
            print(
                f"[{idx}/{total_count}] {iid} ({cid}) -> resumed (model={cached['model']}, "
                f"audit={'PASS' if cached['audit']['passed'] else 'FAIL'})",
                flush=True,
            )
            continue

        ctx = build_explainer_context(
            iid,
            cid,
            evidence_all[iid][cid],
            include_runbook_notes=include_runbook_notes,
        )

        def _invoke() -> dict[str, Any]:
            if mode == "fake":
                return run_fake_explainer(ctx)
            return run_gemini_explainer(
                ctx,
                api_key=api_key,
                model_name=MODEL_NAME,
                allow_live_api=True,
                client=gemini_client,
            )

        call_started = time.perf_counter()
        model_label = "fake_offline_tester" if mode == "fake" else MODEL_NAME
        attempts_tracker = [1]
        try:
            output, attempts_used = _call_with_rate_limit_retries(
                _invoke,
                max_retries=max_retries,
                initial_backoff_seconds=initial_backoff_seconds,
                max_backoff_seconds=max_backoff_seconds,
                sleep_fn=sleep_fn,
                label=f"{iid} ({cid})",
                attempts_tracker=attempts_tracker,
            )
            audit = audit_explanation(output["prompt"], output["explanation"], ctx)
            audit_dict = {
                "passed": audit.passed,
                "unsupported_claims": list(audit.unsupported_claims),
                "overclaims": list(audit.overclaims),
                "missing_caveats": list(audit.missing_caveats),
                "blinding_violations": list(audit.blinding_violations),
            }
            results_by_key[key] = {
                **output,
                "attempts": attempts_used,
                "stratum": entry["stratum"],
                "audit": audit_dict,
            }
            failures_by_key.pop(key, None)
            print(
                f"[{idx}/{total_count}] {iid} ({cid}) -> audit={'PASS' if audit.passed else 'FAIL'} "
                f"(model={output['model']}, time={output['generated_at_utc']}, {output['latency_seconds']}s)",
                flush=True,
            )
        except Exception as exc:
            elapsed = round(time.perf_counter() - call_started, 3)
            failures_by_key[key] = {
                "incident_id": iid,
                "condition_id": cid,
                "stratum": entry["stratum"],
                "model": model_label,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "latency_seconds": elapsed,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "attempts": attempts_tracker[0],
            }
            results_by_key.pop(key, None)
            print(
                f"[{idx}/{total_count}] {iid} ({cid}) -> FAILED ({type(exc).__name__}: {exc})",
                flush=True,
            )

        # Save after every single incident so crashes/rate limits never lose finished work.
        checkpoint = _build_checkpoint_payload(mode, eval_config_path, planned_keys, results_by_key, failures_by_key)
        _write_json_atomic(target_path, checkpoint)
        if mode == "gemini" and human_sheet_path is not None:
            _update_human_sheet_audit_columns(human_sheet_path, results_by_key, failures_by_key)

    final_payload = _build_checkpoint_payload(mode, eval_config_path, planned_keys, results_by_key, failures_by_key)
    _write_json_atomic(target_path, final_payload)
    if mode == "gemini" and human_sheet_path is not None:
        _update_human_sheet_audit_columns(human_sheet_path, results_by_key, failures_by_key)
    return final_payload


def main() -> None:
    """CLI entry point for fake dry-run checks or approved live Gemini evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate Part 8 explainer on 20 committed test cases.")
    parser.add_argument("--mode", choices=["fake", "gemini"], default="fake")
    parser.add_argument("--allow-live-api", action="store_true")
    parser.add_argument("--no-runbook-notes", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--initial-backoff", type=float, default=5.0)
    parser.add_argument("--max-backoff", type=float, default=60.0)
    args = parser.parse_args()

    payload = run_evaluation(
        mode=args.mode,
        allow_live_api=args.allow_live_api,
        include_runbook_notes=not args.no_runbook_notes,
        resume=not args.no_resume,
        max_retries=args.max_retries,
        initial_backoff_seconds=args.initial_backoff,
        max_backoff_seconds=args.max_backoff,
    )
    target = FAKE_DRYRUN_OUTPUT_PATH if args.mode == "fake" else LIVE_OUTPUT_PATH
    print(
        f"Saved {payload['completed_incidents']}/{payload['total_incidents']} results "
        f"({payload['failed_incidents']} failures) to {target}.",
        flush=True,
    )
    if payload["failed_incidents"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
