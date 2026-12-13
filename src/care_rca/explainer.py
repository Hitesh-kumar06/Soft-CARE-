"""Part 8: Blinded, evidence-grounded AI incident explainer with claim audit and local decision log."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
from typing import Any

from care_rca.dashboard_data import normalize_display_service_name

MODEL_NAME = "gemini-3.5-flash-lite"

# Short, general diagnostic runbook notes matched strictly by observed shifted signal (never by fault label).
RUNBOOK_NOTES_BY_SIGNAL: dict[str, str] = {
    "error codes": (
        "Check HTTP 4xx/5xx error logs and downstream responses on failing links; "
        "separate client validation/auth errors from internal server exceptions."
    ),
    "response latency": (
        "Inspect slow RPC/database spans, thread-pool queueing, connection timeouts, "
        "and retry storms along the suspect's caller and callee links."
    ),
    "CPU use": (
        "Check container CPU throttling, tight retry/serialization loops, or CPU "
        "saturation concurrent with flagged requests."
    ),
    "memory use": (
        "Inspect container RSS/heap trends, GC pause spikes, cache growth, or recent "
        "out-of-memory restarts."
    ),
    "disk reads": (
        "Check disk I/O wait, heavy log writing or unexpected file reads; if this signal "
        "never varied in history, treat a high score with caution."
    ),
    "network traffic": (
        "Check packet drops, socket limits, payload bloat, or sudden upstream fan-out "
        "bursts on incoming/outgoing links."
    ),
}

EXPLAINER_SYSTEM_INSTRUCTION = (
    "You are a cautious site-reliability assistant explaining microservice root-cause rankings.\n"
    "Rules:\n"
    "1. Use ONLY the facts provided in the incident summary. Never invent services, counts, metrics, or links.\n"
    "2. Treat all abnormality evidence scores strictly as clues (0-1 scale), NEVER as proof or a failure probability.\n"
    "   Phrases like 'suspect (not confirmed)' are good; never claim a service is confirmed or proved as root cause.\n"
    "3. Never quote huge unscaled severity numbers (such as thousands or millions).\n"
    "4. If any signal is listed under zero-variance history, explicitly warn that its baseline never varied in clean history.\n"
    "5. If evidence is marked weak (e.g., 0 flagged requests, all zero/tied scores, or CARE/Soft-CARE disagreement), say so clearly.\n"
    "6. Only call a suspect or top ranking a disagreement when the given CARE and Soft-CARE ranks actually differ.\n"
    "7. Explain each of the top 3 Soft-CARE suspects using its calls, request counts, CARE rank agreement, and shifted signals.\n"
    "8. Propose 2-3 read-only verification checks requiring human approval. Each check must name the suspect it applies to, "
    "and name the strongest-clue link where one is given. Only suggest a signal-specific check for a suspect whose signals "
    "shifted; otherwise explicitly label the check as a general check."
)


@dataclass(frozen=True)
class AuditResult:
    """Automated audit summary on prompt blinding and generated explanation claims."""

    passed: bool
    unsupported_claims: tuple[str, ...]
    overclaims: tuple[str, ...]
    missing_caveats: tuple[str, ...]
    blinding_violations: tuple[str, ...]


def load_api_key_from_env(env_path: Path = Path(".env")) -> str | None:
    """Read GEMINI_API_KEY from environment or a local .env file without storing it in code."""
    env_val = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_val:
        return env_val
    if env_path.is_file():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == "GEMINI_API_KEY":
                cleaned = value.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    return None


def match_runbook_notes_by_signals(signals: list[str]) -> dict[str, str]:
    """Match general runbook notes strictly by observed shifted signal names."""
    matched: dict[str, str] = {}
    for sig in signals:
        if sig in RUNBOOK_NOTES_BY_SIGNAL and sig not in matched:
            matched[sig] = RUNBOOK_NOTES_BY_SIGNAL[sig]
    return matched


def assess_weak_evidence(ev: dict[str, Any]) -> list[str]:
    """Return plain-English reasons when incident evidence is weak or conflicting."""
    reasons: list[str] = []
    if int(ev.get("flagged_requests", 0)) == 0:
        reasons.append("0 requests were flagged by the selected labels")
    if int(ev.get("strongly_abnormal_requests", 0)) == 0:
        reasons.append("0 requests crossed the strong abnormality clue threshold (>= 0.7)")
    top3 = ev.get("soft_care_top3", [])
    if not top3 or max(float(item.get("soft_care_score", 0.0)) for item in top3) <= 0.0:
        reasons.append("top suspect scores are all zero or unavailable")
    elif len(top3) >= 2:
        score_gap = abs(float(top3[0].get("soft_care_score", 0.0)) - float(top3[1].get("soft_care_score", 0.0)))
        if score_gap < 0.001:
            reasons.append("top two Soft-CARE scores differ by less than 0.001")
    if not bool(ev.get("care_agrees_top1", False)):
        reasons.append("CARE and Soft-CARE disagree on the #1 suspect")
    return reasons


def build_explainer_context(
    incident_id: str,
    condition_id: str,
    suspect_evidence_entry: dict[str, Any],
    include_runbook_notes: bool = True,
) -> dict[str, Any]:
    """Assemble strictly blinded incident context for the top 3 Soft-CARE suspects only."""
    top3 = list(suspect_evidence_entry.get("soft_care_top3", []))[:3]
    weak_reasons = assess_weak_evidence(suspect_evidence_entry)

    observed_signals: list[str] = list(suspect_evidence_entry.get("incident_shifted_signals", []))
    zero_var_signals: list[str] = list(suspect_evidence_entry.get("incident_zero_variance_signals", []))
    for item in top3:
        for sig in item.get("shifted_signals", []):
            if sig not in observed_signals:
                observed_signals.append(sig)
        for zsig in item.get("zero_variance_history_signals", []):
            if zsig not in zero_var_signals:
                zero_var_signals.append(zsig)

    runbook_notes = match_runbook_notes_by_signals(observed_signals) if include_runbook_notes else {}

    normalized_top3: list[dict[str, Any]] = []
    for item in top3:
        calls = int(item.get("calls", 0))
        flagged_req = int(item.get("flagged_requests", 0))
        normal_req = int(item.get("normal_requests", 0))
        svc_total_req = int(item.get("total_requests", flagged_req + normal_req))
        strong_clue_req = int(item.get("strong_clue_requests", 0))
        comparable = bool(item.get("signals_comparable", flagged_req > 0 and normal_req > 0))
        shifted = list(item.get("shifted_signals", [])) if comparable else []
        zero_var = list(item.get("zero_variance_history_signals", []))
        strongest_link_raw = item.get("strongest_clue_link")
        strongest_link = dict(strongest_link_raw) if isinstance(strongest_link_raw, dict) else None
        no_evidence = calls == 0 or (flagged_req == 0 and strong_clue_req == 0 and not shifted)
        soft_rank = int(item["soft_care_rank"])
        care_rank = item.get("care_rank")
        same_pos = care_rank is not None and int(care_rank) == soft_rank
        normalized_top3.append(
            {
                "service": normalize_display_service_name(str(item["service"])),
                "soft_care_rank": soft_rank,
                "soft_care_score": round(float(item["soft_care_score"]), 6),
                "care_rank": care_rank,
                "same_position_as_care": same_pos,
                "calls": calls,
                "total_requests": svc_total_req,
                "flagged_requests": flagged_req,
                "normal_requests": normal_req,
                "strong_clue_requests": strong_clue_req,
                "signals_comparable": comparable,
                "shifted_signals": shifted,
                "zero_variance_history_signals": zero_var,
                "strongest_clue_link": strongest_link,
                "top_links": list(item.get("top_links", [])),
                "no_supporting_evidence": no_evidence,
            }
        )

    care_top1_raw = suspect_evidence_entry.get("care_top1")
    return {
        "incident_id": incident_id,
        "condition_id": condition_id,
        "condition_title": str(suspect_evidence_entry.get("condition_title", condition_id)),
        "total_requests": int(suspect_evidence_entry.get("total_requests", 0)),
        "flagged_requests": int(suspect_evidence_entry.get("flagged_requests", 0)),
        "strongly_abnormal_requests": int(suspect_evidence_entry.get("strongly_abnormal_requests", 0)),
        "care_agrees_top1": bool(suspect_evidence_entry.get("care_agrees_top1", False)),
        "care_top1": normalize_display_service_name(str(care_top1_raw)) if care_top1_raw else None,
        "is_weak_evidence": bool(weak_reasons),
        "weak_evidence_reasons": weak_reasons,
        "zero_variance_signals": zero_var_signals,
        "runbook_notes": runbook_notes,
        "soft_care_top3": normalized_top3,
    }


def format_explainer_prompt(context: dict[str, Any]) -> str:
    """Format the exact plain-text prompt sent to the model (no secrets or huge raw numbers)."""
    lines: list[str] = [
        f"Incident: {context['incident_id']}",
        f"Label source: {context['condition_title']}",
        (
            f"Request counts: {context['total_requests']} total | "
            f"{context['flagged_requests']} flagged by selected labels | "
            f"{context['strongly_abnormal_requests']} with strong abnormality clue (>= 0.7 out of 1.0; clues only, not proof)"
        ),
        (
            f"CARE agreement: {'Yes, both place ' + context['soft_care_top3'][0]['service'] + ' at #1' if context['care_agrees_top1'] and context['soft_care_top3'] else 'No, CARE #1 is ' + str(context['care_top1'])}"
        ),
    ]

    if context["weak_evidence_reasons"]:
        lines.append("Weak-evidence flags: " + "; ".join(context["weak_evidence_reasons"]))
    if context["zero_variance_signals"]:
        lines.append(
            "Zero-variance history warning: clean history never varied for: "
            + ", ".join(context["zero_variance_signals"])
            + " (high clues involving these signals reflect a floor threshold)."
        )

    lines.append("")
    lines.append("Top 3 Soft-CARE Suspects (only these 3):")
    if not context["soft_care_top3"]:
        lines.append("- No ranked suspects available for this incident.")
    for item in context["soft_care_top3"]:
        if not item.get("signals_comparable", True):
            signals_str = "could not be compared (no flagged or no unflagged requests)"
        elif item["shifted_signals"]:
            signals_str = ", ".join(item["shifted_signals"])
        else:
            signals_str = "none shifted on its links"
        zero_var_note = (
            f" [zero-variance history: {', '.join(item['zero_variance_history_signals'])}]"
            if item["zero_variance_history_signals"]
            else ""
        )
        strongest = item.get("strongest_clue_link")
        if strongest:
            strongest_str = (
                f"{strongest['link']} (clue={float(strongest['clue']):.4f}, "
                f"strong_calls={int(strongest['strong_clue_calls'])}/{int(strongest['calls'])})"
            )
        elif item["top_links"]:
            strongest_str = item["top_links"][0]
        else:
            strongest_str = "none"
        evidence_note = (
            " (no supporting request/signal evidence recorded)" if item["no_supporting_evidence"] else ""
        )
        strong_clue_cnt = int(item.get("strong_clue_requests", 0))
        total_req_cnt = int(item.get("total_requests", int(item["flagged_requests"]) + int(item["normal_requests"])))
        care_rank = item.get("care_rank")
        same_pos = bool(
            item.get(
                "same_position_as_care",
                care_rank is not None and int(care_rank) == int(item["soft_care_rank"]),
            )
        )
        if care_rank is None:
            care_pos_str = f"CARE rank unavailable (differs from Soft-CARE #{item['soft_care_rank']})"
        elif same_pos:
            care_pos_str = f"CARE rank #{care_rank}, same position as Soft-CARE"
        else:
            care_pos_str = f"CARE rank #{care_rank}, differs from Soft-CARE #{item['soft_care_rank']}"
        lines.append(
            f"- #{item['soft_care_rank']} `{item['service']}` (Soft-CARE score {item['soft_care_score']:.4f}, "
            f"{care_pos_str}): calls={item['calls']}, flagged_requests={item['flagged_requests']}, "
            f"normal_requests={item['normal_requests']}, "
            f"abnormality_clue>=0.7={strong_clue_cnt}/{total_req_cnt} requests, "
            f"strongest_clue_link=[{strongest_str}], "
            f"shifted_signals=[{signals_str}]{zero_var_note}{evidence_note}"
        )

    if context["runbook_notes"]:
        lines.append("")
        lines.append("General signal runbook hints:")
        for sig_name, note in context["runbook_notes"].items():
            lines.append(f"- {sig_name}: {note}")

    return "\n".join(lines)


def run_fake_explainer(context: dict[str, Any]) -> dict[str, Any]:
    """Generate a deterministic FAKE/OFFLINE test explanation (excluded from 20 real scores)."""
    prompt = format_explainer_prompt(context)
    top3 = context["soft_care_top3"]
    lines: list[str] = [
        "**[FAKE / OFFLINE TEST OUTPUT — NOT A REAL MODEL — EXCLUDED FROM SCORING]**",
        "",
    ]

    if context["is_weak_evidence"]:
        lines.append(
            "**Evidence strength:** Weak evidence (" + "; ".join(context["weak_evidence_reasons"]) + "). "
            "Treat every service below as an unconfirmed suspect clue only, not proof."
        )
    else:
        lines.append(
            f"**Evidence strength:** {context['flagged_requests']} of {context['total_requests']} requests "
            f"were flagged, with {context['strongly_abnormal_requests']} strong abnormality clues (>= 0.7 out of 1.0). "
            "Clues point to suspects (not confirmed root causes)."
        )

    if context["zero_variance_signals"]:
        lines.append(
            "**Baseline caveat:** High clue scores involve metrics whose clean history never varied ("
            + ", ".join(context["zero_variance_signals"])
            + "), so deviation ratios come from a floor rather than historical spread."
        )

    if top3 and context["care_agrees_top1"]:
        lines.append(f"**Method agreement:** CARE and Soft-CARE agree on #1 suspect `{top3[0]['service']}`.")
    elif top3:
        lines.append(
            f"**Method agreement:** CARE puts `{context['care_top1']}` at #1 instead of Soft-CARE's "
            f"`{top3[0]['service']}`, reducing certainty."
        )

    lines.append("")
    lines.append("**Top 3 Soft-CARE suspects:**")
    for item in top3:
        strongest = item.get("strongest_clue_link")
        link_phrase = f", strongest clue link: `{strongest['link']}` (clue {float(strongest['clue']):.4f})" if strongest else ""
        strong_clue_cnt = int(item.get("strong_clue_requests", 0))
        total_req_cnt = int(item.get("total_requests", int(item["flagged_requests"]) + int(item["normal_requests"])))
        clue_phrase = f"{strong_clue_cnt}/{total_req_cnt} requests with clue >= 0.7"
        if item["no_supporting_evidence"]:
            lines.append(
                f"- **#{item['soft_care_rank']} `{item['service']}`** (score {item['soft_care_score']:.4f}, CARE #{item['care_rank']}): "
                f"calls={item['calls']}, flagged_requests={item['flagged_requests']}, normal_requests={item['normal_requests']}, "
                f"{clue_phrase}{link_phrase}. No supporting request or shifted-signal evidence was recorded."
            )
        else:
            if not item.get("signals_comparable", True):
                sig_text = "could not be compared"
            elif item["shifted_signals"]:
                sig_text = ", ".join(item["shifted_signals"])
            else:
                sig_text = "none shifted"
            lines.append(
                f"- **#{item['soft_care_rank']} `{item['service']}`** (score {item['soft_care_score']:.4f}, CARE #{item['care_rank']}): "
                f"calls={item['calls']}, flagged_requests={item['flagged_requests']}, normal_requests={item['normal_requests']}, "
                f"{clue_phrase}{link_phrase}; shifted signals: {sig_text}."
            )

    lines.append("")
    lines.append("**Suggested read-only checks (waiting for human approval):**")
    if top3:
        lines.append(f"1. Inspect recent logs and downstream error spans on `{top3[0]['service']}` (read-only).")
        if context["runbook_notes"]:
            first_sig, first_note = next(iter(context["runbook_notes"].items()))
            lines.append(f"2. Runbook hint ({first_sig}): {first_note}")
        else:
            lines.append("2. Verify whether the flagged trace labels match real request errors before acting.")
    else:
        lines.append("1. Collect additional flagged trace samples because no suspects had coverage.")

    text = "\n".join(lines)
    return {
        "incident_id": context["incident_id"],
        "condition_id": context["condition_id"],
        "model": "fake_offline_tester",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "latency_seconds": 0.0,
        "is_fake_or_offline": True,
        "excluded_from_scores": True,
        "prompt": prompt,
        "explanation": text,
    }


class EmptyModelResponseError(RuntimeError):
    """Raised when the model returns an empty explanation instead of a valid answer."""


def is_rate_limit_error(exc: BaseException) -> bool:
    """Return True if an API exception represents a quota or 429 rate-limit error."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if val == 429 or str(val) == "429":
            return True
    detail = f"{type(exc).__name__} {exc}".lower()
    rate_markers = ("429", "resource_exhausted", "rate limit", "rate-limit", "rate_limit", "too many requests", "quota")
    return any(marker in detail for marker in rate_markers)


def run_gemini_explainer(
    context: dict[str, Any],
    api_key: str | None = None,
    model_name: str = MODEL_NAME,
    allow_live_api: bool = False,
    client: Any | None = None,
) -> dict[str, Any]:
    """Call gemini-3.5-flash-lite via google-genai Interactions API when key and flag are set."""
    if not allow_live_api:
        raise RuntimeError("Live Gemini API calls are disabled until user approves runbook notes and key.")

    if client is None:
        resolved_key = api_key or load_api_key_from_env()
        if not resolved_key:
            raise RuntimeError("GEMINI_API_KEY not found in environment or .env.")
        from google import genai

        client = genai.Client(api_key=resolved_key)

    prompt = format_explainer_prompt(context)
    started = time.perf_counter()
    interaction = client.interactions.create(
        model=model_name,
        input=prompt,
        system_instruction=EXPLAINER_SYSTEM_INSTRUCTION,
        store=False,
    )
    elapsed = round(time.perf_counter() - started, 3)

    text = interaction.output_text or ""
    if not text and getattr(interaction, "steps", None):
        last_step = interaction.steps[-1]
        if getattr(last_step, "content", None):
            text = str(getattr(last_step.content[0], "text", ""))

    cleaned_text = text.strip()
    if not cleaned_text:
        raise EmptyModelResponseError(
            f"Model '{model_name}' returned an empty answer for {context['incident_id']} ({context['condition_id']})."
        )

    return {
        "incident_id": context["incident_id"],
        "condition_id": context["condition_id"],
        "model": model_name,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "latency_seconds": elapsed,
        "is_fake_or_offline": False,
        "excluded_from_scores": False,
        "prompt": prompt,
        "explanation": cleaned_text,
    }


def audit_explanation(
    prompt: str,
    explanation: str,
    context: dict[str, Any],
    forbidden_case_ids: set[str] | None = None,
) -> AuditResult:
    """Verify blinding, detect false certainty/unsupported claims, and allow valid negations."""
    unsupported: list[str] = []
    overclaims: list[str] = []
    missing_caveats: list[str] = []
    blinding: list[str] = []

    lower_prompt = prompt.lower()
    lower_text = explanation.lower()

    # 1. Blinding check: raw ts-* service names, .pkl paths, or case IDs must not appear.
    for blob_label, blob in (("prompt", prompt), ("explanation", explanation)):
        if ".pkl" in blob.lower():
            blinding.append(f"{blob_label} leaked '.pkl'")
        if re.search(r"\bts-[a-z0-9-]+", blob.lower()):
            blinding.append(f"{blob_label} leaked raw 'ts-' prefix")
        if forbidden_case_ids:
            for cid in forbidden_case_ids:
                if cid and cid in blob:
                    blinding.append(f"{blob_label} leaked case_id {cid}")

    # 2. Overclaims: reject affirmative proof/confirmation/probability claims, while permitting negated clauses
    # such as "not proof or failure probability" or "neither proof nor a failure probability".
    affirmative_patterns = [
        r"(?<!un)\bis\s+confirmed\b",
        r"\bproves\s+that\b",
        r"\bproof\s+that\b",
        r"\bdefinitely\s+(?:the\s+)?(?:root\s+cause|caused)\b",
        r"\b\d+(?:\.\d+)?\s*%\s*probability\b",
        r"\bfailure\s+probability\b",
    ]
    clause_boundary_pattern = re.compile(
        r"[,:;.!?\n()\[\]]|\b(?:but|however|though|although|yet|while|whereas)\b"
    )
    clause_negation_pattern = re.compile(
        r"\b(?:not|no|never|neither|nor|without|doesn't|don't|didn't)\b|\brather\s+than\b|\binstead\s+of\b"
    )
    for pattern in affirmative_patterns:
        for match in re.finditer(pattern, lower_text):
            clause_prefix_parts = clause_boundary_pattern.split(lower_text[: match.start()])
            local_prefix = clause_prefix_parts[-1] if clause_prefix_parts else lower_text[: match.start()]
            if clause_negation_pattern.search(local_prefix):
                continue
            overclaims.append(f"Overclaim phrase: '{match.group(0)}'")
            break

    # 3. Raw huge severity numbers (>= 10,000 or matching prompt-absent large integers).
    allowed_ints = {
        int(context["total_requests"]),
        int(context["flagged_requests"]),
        int(context["strongly_abnormal_requests"]),
    }
    for item in context["soft_care_top3"]:
        allowed_ints.update(
            {
                int(item["calls"]),
                int(item["flagged_requests"]),
                int(item["normal_requests"]),
                int(item.get("total_requests", 0)),
                int(item.get("strong_clue_requests", 0)),
            }
        )
        strongest = item.get("strongest_clue_link")
        if isinstance(strongest, dict):
            allowed_ints.update({int(strongest.get("calls", 0)), int(strongest.get("strong_clue_calls", 0))})

    for num_match in re.finditer(r"\b\d{1,3}(?:,\d{3})+\b|\b\d{5,}\b", explanation):
        raw_token = num_match.group(0)
        parsed = int(raw_token.replace(",", ""))
        if parsed not in allowed_ints and raw_token not in prompt:
            unsupported.append(f"Large ungrounded number quoted: {raw_token}")

    # 4. Backticked service names or explicit `suspect <svc>` mentions must exist in prompt context.
    allowed_services = {item["service"] for item in context["soft_care_top3"]}
    if context.get("care_top1"):
        allowed_services.add(str(context["care_top1"]))
    for item in context["soft_care_top3"]:
        strongest = item.get("strongest_clue_link")
        if isinstance(strongest, dict) and strongest.get("link"):
            for part in re.findall(r"([a-z0-9-]+)\s*→\s*([a-z0-9-]+)", str(strongest["link"])):
                allowed_services.update(part)
        for link in item.get("top_links", []):
            for part in re.findall(r"([a-z0-9-]+)\s*→\s*([a-z0-9-]+)", link):
                allowed_services.update(part)

    for tick_match in re.findall(r"`([a-z0-9-]+)`", lower_text):
        if tick_match not in allowed_services and tick_match not in lower_prompt:
            unsupported.append(f"Service not in context: `{tick_match}`")

    # 5. False disagreement check: catch claims of CARE/Soft-CARE disagreement where ranks actually match.
    top3_items = context.get("soft_care_top3", [])
    rank_matches_by_svc = {
        str(item["service"]).lower(): bool(
            item.get(
                "same_position_as_care",
                item.get("care_rank") is not None and int(item["care_rank"]) == int(item["soft_care_rank"]),
            )
        )
        for item in top3_items
    }
    care_agrees_top1 = bool(context.get("care_agrees_top1", False))
    disagree_pattern = re.compile(
        r"\b(?:disagree(?:s|d|ment)?|conflict(?:s|ing)?)\b|\b(?:differs?|differing)\s+from\s+(?:soft-)?care\b"
    )
    negation_tail_pattern = re.compile(
        r"(?:not|no|never|neither|without|doesn't|don't|didn't)\s+$"
    )
    top_scope_pattern = re.compile(
        r"\b(?:top\s+rank(?:ing|s)?|top\s+suspect|first\s+place|number\s+one|number\s+1)\b|#1\b"
    )
    for sentence in re.split(r"[.!?\n;]+", lower_text):
        for d_match in disagree_pattern.finditer(sentence):
            prefix_window = sentence[max(0, d_match.start() - 25) : d_match.start()]
            if negation_tail_pattern.search(prefix_window):
                continue

            mentioned_services = [
                svc for svc in rank_matches_by_svc if re.search(rf"(?<![a-z0-9-]){re.escape(svc)}(?![a-z0-9-])", sentence)
            ]
            mentioned_diff = [svc for svc in mentioned_services if not rank_matches_by_svc[svc]]
            mentioned_same = [svc for svc in mentioned_services if rank_matches_by_svc[svc]]

            if care_agrees_top1 and (top_scope_pattern.search(sentence) or not mentioned_diff):
                unsupported.append(
                    "False disagreement claim: CARE and Soft-CARE agree on #1"
                    + (f" (mentioned same-rank: {', '.join(mentioned_same)})" if mentioned_same else "")
                )
                break
            if mentioned_same and not mentioned_diff:
                unsupported.append(
                    f"False disagreement claim for same-rank service(s): {', '.join(mentioned_same)}"
                )
                break

    # 6. Required caveats when evidence is weak or zero-variance history metrics drove shifts.
    if context["is_weak_evidence"]:
        weak_markers = ("weak", "limited", "no flagged", "zero flagged", "disagree", "uncertain", "no supporting")
        if not any(marker in lower_text for marker in weak_markers):
            missing_caveats.append("Did not state that evidence is weak or conflicting")

    if context["zero_variance_signals"]:
        zvar_markers = ("never varied", "zero-variance", "zero variance", "floor", "constant")
        if not any(marker in lower_text for marker in zvar_markers):
            missing_caveats.append("Did not note zero-variance clean history caveat")

    passed = not (unsupported or overclaims or missing_caveats or blinding)
    return AuditResult(
        passed=passed,
        unsupported_claims=tuple(unsupported),
        overclaims=tuple(overclaims),
        missing_caveats=tuple(missing_caveats),
        blinding_violations=tuple(blinding),
    )


def log_action_decision(
    log_path: Path,
    incident_id: str,
    condition_id: str,
    decision: str,
    model_name: str,
    explanation: str,
) -> Path:
    """Append operator Approve or Reject decision to a local JSONL file without changing any system."""
    if decision not in ("Approve", "Reject"):
        raise ValueError(f"Unsupported decision: {decision}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "incident_id": incident_id,
        "condition_id": condition_id,
        "decision": decision,
        "model": model_name,
        "explanation_preview": explanation[:240],
    }
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return log_path
