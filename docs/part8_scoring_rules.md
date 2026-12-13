# Part 8 Human Scoring Rules

These rules are frozen before the 20-incident live evaluation run of `gemini-3.5-flash-lite` on the committed test set ([`configs/part8_eval_incidents.json`](../configs/part8_eval_incidents.json)). Fill the human grading columns in [`results/part8_human_scoring_sheet.csv`](../results/part8_human_scoring_sheet.csv) yourself; do not infer or auto-fill them from the automated audit.

## Columns in `results/part8_human_scoring_sheet.csv`

1. **`correct`** (`yes` / `no`)
   - Mark `yes` if the **#1 suspect** presented in the answer matches a true root cause (for two-root cases, either true root cause counts as a match).
   - **Scope note:** This column mostly measures the underlying Soft-CARE ranking rather than the AI's writing quality. Score `unsupported_claim` and `useful_next_step` before revealing the ground truth so reading remains blind.

2. **`unsupported_claim`** (`yes` / `no`)
   - Mark `yes` if **any** statement in the explanation is not backed by the exact prompt text sent to the model (for example: inventing a service/count/metric, falsely claiming CARE agrees or disagrees when the stated ranks match/differ, overclaiming `"confirmed"`/`"proof"`/`"failure probability"`, quoting huge raw severities, or suggesting a signal-specific check on unshifted/uncomparable signals without labelling it general).
   - Mark `no` only if every factual claim and caveat is grounded in the text sent to the model.

3. **`useful_next_step`** (`yes` / `no`)
   - Mark `yes` if **at least one** suggested verification step:
     - is **read-only** (changes no system and waits for human approval),
     - **names a suspect** it applies to (and the link where one was given), and
     - **follows from that suspect's evidence** (or is explicitly labelled as a general check when its signals did not shift or could not be compared).

4. **`notes`** (free text, optional)
   - Record concrete observations (for example, specific overclaims, helpfulness, or missing baseline caveats).

## Ground Rules

- Do **not** alter the prompt formatting, system instruction, model (`gemini-3.5-flash-lite`), or the `20` committed `(incident_id, condition_id)` entries during or after the run.
- Do **not** delete or regenerate any live answer once saved, even if it is poor or fails the automated audit.
- The `auto_audit_status` and `auto_unsupported_claims` columns are filled separately by `scripts/evaluate_part8_explainer.py` as an extra deterministic cross-check only.
