# AI-Based Resume Screening System

Minimal reproducible baseline for resume–job matching, ranking evaluation, fairness checks, and SHAP explanations.

## Quick Start

### Option 1: GUI Dashboard (Recommended)
```bash
# Install dependencies
pip install -r requirements.txt

# Launch integrated dashboard
python run_dashboard.py
```

### Option 2: Command Line Interface
```bash
python -m src.cli.run_pipeline --resumes data/samples/resumes.jsonl --jobs data/samples/jobs.jsonl --top_k 5 --threshold 0.7 --relevance_threshold 0.5
```

## Prerequisites
- Python 3.10+
- Create a venv: `python -m venv .venv` and activate it.

## Installation
```bash
pip install -r requirements.txt
```

## Usage

### Integrated Dashboard (GUI)

The dashboard provides a complete graphical interface with:

**Features:**
- 🚀 **Pipeline Execution**: Run experiments with different parameters
- 📊 **Real-time Progress**: Monitor pipeline execution with progress bars  
- 📈 **Results Visualization**: Interactive charts and detailed analysis
- ⚖️ **Fairness Assessment**: Bias metrics and interpretation
- 📝 **Run History**: Track and compare multiple experiments
- 💾 **Export Capabilities**: Save results and charts

**Launch GUI:**
```bash
python run_dashboard.py
```

**GUI Parameters:**
- **Top K Candidates**: Number of top candidates to return per job (default: 5)
- **Score Threshold**: Business decision threshold for candidate selection (default: 0.7)
- **Relevance Threshold**: Evaluation threshold for measuring system performance (default: 0.5)

### Command Line Interface

**Basic Usage:**
```bash
python -m src.cli.run_pipeline --resumes data/samples/resumes.jsonl --jobs data/samples/jobs.jsonl --top_k 5 --threshold 0.7 --relevance_threshold 0.5
```

**Parameters:**
- `--relevance_threshold`: Similarity score threshold for considering candidates relevant in evaluation metrics (default: 0.5)
- `--threshold`: Score threshold for candidate selection/hiring decisions (default: 0.7)  
- `--top_k`: Number of top candidates to return per job (default: 5)

**Setup Example (PowerShell):**
```powershell
# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Run with JSONL inputs
python -m src.cli.run_pipeline --resumes data/samples/resumes.jsonl --jobs data/samples/jobs.jsonl --top_k 5 --threshold 0.7

# Run with CSV inputs (column names: id,name,text,gender_proxy)
python -m src.cli.run_pipeline --resumes data/samples/Resume.csv --jobs data/samples/jobs.jsonl --top_k 5
```

## Sample Data

Demo data is available in `data/samples/`:
- `resumes.jsonl` - Sample resume data 
- `jobs.jsonl` - Sample job postings
- `Resume.csv` - Alternative CSV format for resumes

## Technical Notes

- The first run will download a sentence-transformers model (requires internet) and may take a minute.
- If you prefer a CPU-only PyTorch install, install a CPU-only torch wheel before `pip install -r requirements.txt`.
- This scaffold provides a baseline mode (no debiasing) and an adversarial placeholder.
- Fairness metrics use `gender_proxy` if present in resumes for demo only.
- SHAP explanations are illustrative and lightweight.

## Architecture

```
src/
├── cli/          # Command line interface
├── data/         # Data preprocessing
├── embedding/    # Text encoding with sentence-transformers
├── matching/     # Candidate ranking algorithms
├── eval/         # Evaluation metrics (Precision@K, NDCG@K, fairness)
├── explain/      # SHAP-based explanations
├── fairness/     # Adversarial debiasing (placeholder)
└── gui/          # Tkinter dashboard interface
```

## Key Components

- **Embedding Model**: all-MiniLM-L6-v2 (sentence-transformers)
- **Similarity**: Cosine similarity between job and resume embeddings
- **Evaluation**: Precision@K, NDCG@K with configurable relevance thresholds
- **Fairness**: Demographic parity and equalized odds metrics
- **Explainability**: SHAP-based feature importance (placeholder for token-level explanations)
