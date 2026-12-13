# Soft-CARE-

Clean, CPU-friendly implementation and evaluation of **CARE** (Context-Aware Root-Cause Identification) and **Soft-CARE** on the TraceRCA TrainTicket benchmark.

## 1. Clone and Setup (`.venv`, **Python 3.11 required**)

`pyproject.toml` requires Python `>=3.11,<3.12`. If your default `python` on `PATH` is Python 3.12/3.13, `python -m venv .venv` will fail during `pip install` — explicitly invoke Python 3.11 instead:

```powershell
git clone https://github.com/Hitesh-kumar06/Soft-CARE-.git
cd Soft-CARE-

# Create .venv with Python 3.11 (adjust path if installed elsewhere, or use `py -3.11` if registered)
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv
.\.venv\Scripts\python.exe --version   # must print Python 3.11.x
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

> Calling `.\.venv\Scripts\python.exe` directly avoids PowerShell `Activate.ps1` execution-policy errors.

## 2. Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -v
```

On a fresh clone (without optional `data/raw/A/` or `reference_care/`), `51` unit tests pass and `8` integration tests skip cleanly; `1` slow 200-case equivalence test (`test_blend_zero_matches_care_across_all_200_cases`) is deselected via `-k`.

## 3. Open the Part 7 Dashboard (Streamlit)

Pre-exported blind JSON payloads are already committed under `results/`, so on a fresh clone you can start the dashboard immediately without downloading the raw dataset:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

### Optional: Re-export Dashboard / Part 8 Data from Raw `.pkl` Traces

`scripts/export_dashboard_data.py` and `scripts/export_part8_suspect_evidence.py` require the raw TraceRCA TrainTicket `A` folder under `data/raw/A/` (Zenodo record `20416438`, `A.zip`, MD5 `4714d3e26bff292af37bde33c2f37277`, excluded from Git). Only run these after extracting `data/raw/A/`:

```powershell
.\.venv\Scripts\python.exe scripts/export_dashboard_data.py
.\.venv\Scripts\python.exe scripts/export_part8_suspect_evidence.py
```

## 4. Part 8 AI Explainer (`gemini-3.5-flash-lite` via `google-genai`)

By default the dashboard and `scripts/evaluate_part8_explainer.py --mode fake` use a labelled offline/fake test model (`excluded_from_scores = true`). To enable live `gemini-3.5-flash-lite` explanations, place your key in `.env` (gitignored, never committed):

```text
GEMINI_API_KEY=your-key-from-google-ai-studio
```

And run the 20-incident evaluator with `--mode gemini --allow-live-api` (checkpoints and resumes automatically after each incident).
