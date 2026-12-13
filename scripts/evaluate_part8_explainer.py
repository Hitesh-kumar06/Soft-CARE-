"""Evaluate the Part 8 AI explainer on the 20 committed blind test incidents."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from care_rca.explainer import (
    MODEL_NAME,
    audit_explanation,
    build_explainer_context,
    run_fake_explainer,
    run_gemini_explainer,
)

EVAL_CONFIG_PATH = Path("configs/part8_eval_incidents.json")
SUSPECT_EVIDENCE_PATH = Path("results/dashboard/suspect_evidence.json")
HUMAN_SCORING_SHEET_PATH = Path("results/part8_human_scoring_sheet.csv")
FAKE_DRYRUN_OUTPUT_PATH = Path("results/part8_fake_dryrun_eval.json")
LIVE_OUTPUT_PATH = Path("results/part8_explainer_live_eval.json")


def _update_human_sheet_audit_columns(audit_by_key: dict[tuple[str, str], dict[str, Any]]) -> None:
    """Fill only automated audit columns in the human sheet while preserving blank human grading columns."""
    rows = list(csv.DictReader(HUMAN_SCORING_SHEET_PATH.open("r", encoding="utf-8")))
    fieldnames = list(rows[0].keys())
    for row in rows:
        key = (row["incident_id"], row["condition_id"])
        info = audit_by_key.get(key)
        if info is not None:
            row["auto_audit_status"] = "PASS" if info["passed"] else "FAIL"
            row["auto_unsupported_claims"] = str(len(info["unsupported_claims"]) + len(info["overclaims"]))
    with HUMAN_SCORING_SHEET_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Run fake dry-run checks or approved live Gemini evaluation over the 20 test incidents."""
    parser = argparse.ArgumentParser(description="Evaluate Part 8 explainer on 20 committed test cases.")
    parser.add_argument("--mode", choices=["fake", "gemini"], default="fake")
    parser.add_argument("--allow-live-api", action="store_true")
    parser.add_argument("--include-runbook-notes", action="store_true")
    args = parser.parse_args()

    eval_cfg = json.loads(EVAL_CONFIG_PATH.read_text(encoding="utf-8"))
    evidence_all = json.loads(SUSPECT_EVIDENCE_PATH.read_text(encoding="utf-8"))

    if args.mode == "gemini" and not args.allow_live_api:
        raise RuntimeError(
            "Pass --allow-live-api only after runbook notes are approved and GEMINI_API_KEY is in .env."
        )

    results: list[dict[str, Any]] = []
    audit_by_key: dict[tuple[str, str], dict[str, Any]] = {}

    for idx, entry in enumerate(eval_cfg["incidents"], start=1):
        iid = entry["incident_id"]
        cid = entry["condition_id"]
        ctx = build_explainer_context(
            iid,
            cid,
            evidence_all[iid][cid],
            include_runbook_notes=args.include_runbook_notes,
        )
        if args.mode == "fake":
            output = run_fake_explainer(ctx)
        else:
            output = run_gemini_explainer(ctx, model_name=MODEL_NAME, allow_live_api=True)

        audit = audit_explanation(output["prompt"], output["explanation"], ctx)
        audit_dict = {
            "passed": audit.passed,
            "unsupported_claims": list(audit.unsupported_claims),
            "overclaims": list(audit.overclaims),
            "missing_caveats": list(audit.missing_caveats),
            "blinding_violations": list(audit.blinding_violations),
        }
        audit_by_key[(iid, cid)] = audit_dict
        results.append({**output, "stratum": entry["stratum"], "audit": audit_dict})
        print(f"[{idx}/20] {iid} ({cid}) -> audit={'PASS' if audit.passed else 'FAIL'}", flush=True)

    if args.mode == "fake":
        # Fake answers are never included in the 20 live evaluation scores or human scoring sheet.
        FAKE_DRYRUN_OUTPUT_PATH.write_text(
            json.dumps(
                {
                    "mode": "fake_offline_dryrun",
                    "excluded_from_scores": True,
                    "eval_config": str(EVAL_CONFIG_PATH),
                    "total_incidents": len(results),
                    "audit_pass_count": sum(1 for r in results if r["audit"]["passed"]),
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved fake dry-run check to {FAKE_DRYRUN_OUTPUT_PATH} (excluded from live scores).", flush=True)
    else:
        LIVE_OUTPUT_PATH.write_text(
            json.dumps(
                {
                    "mode": MODEL_NAME,
                    "excluded_from_scores": False,
                    "eval_config": str(EVAL_CONFIG_PATH),
                    "total_incidents": len(results),
                    "audit_pass_count": sum(1 for r in results if r["audit"]["passed"]),
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _update_human_sheet_audit_columns(audit_by_key)
        print(f"Saved live evaluation to {LIVE_OUTPUT_PATH} and updated {HUMAN_SCORING_SHEET_PATH}.", flush=True)


if __name__ == "__main__":
    main()
