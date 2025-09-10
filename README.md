# AI-Based Resume Screening System (Scaffold)

Minimal reproducible baseline for resume–job matching, ranking evaluation, fairness checks, and SHAP explanations.

See `data/samples/` for demo data and `src/cli/run_pipeline.py` for an end-to-end runner.

Prereqs
- Python 3.10+
- Create a venv: `python -m venv .venv` and activate it.

Install
```
pip install -r requirements.txt
```

Example
```
python -m src.cli.run_pipeline --resumes data/samples/resumes.jsonl --jobs data/samples/jobs.jsonl --top_k 5 --threshold 0.7
```

Run (PowerShell)

Create and activate a virtual environment, install dependencies, and run the pipeline (PowerShell):

```powershell
# create venv
python -m venv .venv
# activate (PowerShell)
.\.venv\Scripts\Activate.ps1
# install requirements
pip install -r requirements.txt
# run with JSONL inputs
python -m src.cli.run_pipeline --resumes data/samples/resumes.jsonl --jobs data/samples/jobs.jsonl --top_k 5 --threshold 0.7
# run with CSV inputs (common column names: id,name,text,gender_proxy)
python -m src.cli.run_pipeline --resumes data/samples/Resume.csv --jobs data/samples/jobs.csv --top_k 5
```

Notes
- The first run will download a sentence-transformers model (requires internet) and may take a minute.
- If you prefer a CPU-only PyTorch install, install a CPU-only torch wheel before `pip install -r requirements.txt`.

Notes
- This scaffold provides a baseline mode (no debiasing) and an adversarial placeholder.
- Fairness metrics use `gender_proxy` if present in resumes for demo only.
- SHAP explanations are illustrative and lightweight.
