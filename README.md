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

Notes
- This scaffold provides a baseline mode (no debiasing) and an adversarial placeholder.
- Fairness metrics use `gender_proxy` if present in resumes for demo only.
- SHAP explanations are illustrative and lightweight.
