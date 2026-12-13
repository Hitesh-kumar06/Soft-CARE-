# Soft-CARE-

Clean, CPU-friendly implementation and evaluation of **CARE** (Context-Aware Root-Cause Identification) and **Soft-CARE** on the TraceRCA TrainTicket benchmark.

## Setup (`.venv`, Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -v
```

## Export & Open the Part 7 Dashboard (Streamlit)

The dashboard reads pre-exported JSON files under `results/` (no live `.pkl` loading):

```powershell
.\.venv\Scripts\python.exe scripts/export_dashboard_data.py
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

## Part 8 AI Explainer (`gemini-3.5-flash-lite` via `google-genai`)

Export per-suspect evidence and the `20` blind evaluation IDs:

```powershell
.\.venv\Scripts\python.exe scripts/export_part8_suspect_evidence.py
```

By default the dashboard and `scripts/evaluate_part8_explainer.py --mode fake` use a labelled offline/fake test model (`excluded_from_scores = true`). To enable live `gemini-3.5-flash-lite` explanations once runbook notes are approved, place your key in `.env` (gitignored):

```text
GEMINI_API_KEY=your-key-from-google-ai-studio
```
