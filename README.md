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
- `--model`: Sentence-Transformers model to use (default: all-MiniLM-L6-v2)
- `--mode`: Ranking mode - baseline or adversarial (with debiasing) (default: baseline)
- `--log_level`: Logging level (DEBUG, INFO, WARNING, ERROR) (default: INFO)
- `--log_file`: Optional file path for logging output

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

# Run with adversarial debiasing and debug logging
python -m src.cli.run_pipeline --resumes data/samples/resumes.jsonl --jobs data/samples/jobs.jsonl --mode adversarial --log_level DEBUG
```

## Implementation Details

### Embedding Model
Uses **Sentence-Transformers (all-MiniLM-L6-v2)** for generating semantic embeddings:
- Lightweight and computationally efficient (no GPU required)
- Pre-trained on large text corpora for semantic similarity
- Optimized for sentence-level embeddings
- Produces 384-dimensional normalized vectors

### Embedding Caching
Automatically caches computed embeddings to disk (`.embedding_cache/`) to avoid recomputation across runs, significantly speeding up iterative experiments.

### Comprehensive Evaluation Metrics
Extended evaluation metrics for comprehensive assessment:
- **Precision@K**: Proportion of top-K results that are relevant
- **Recall@K**: Proportion of relevant items found in top-K
- **MAP**: Mean Average Precision across queries
- **MRR**: Mean Reciprocal Rank (position of first relevant item)
- **NDCG@K**: Normalized Discounted Cumulative Gain
- **Ranking Diversity**: Score variance indicating diversity of results

### Structured Logging
All components support configurable logging with file and console output. Control verbosity with `--log_level` and optionally write to file with `--log_file`.

## Sample Data

Demo data is available in `data/samples/`:
- `resumes.jsonl` - Sample resume data 
- `jobs.jsonl` - Sample job postings
- `Resume.csv` - Alternative CSV format for resumes

## Technical Notes

- The first run will download the Sentence-Transformers model (requires internet) and may take a minute.
- If you prefer a CPU-only PyTorch install, install a CPU-only torch wheel before `pip install -r requirements.txt`.
- Embeddings are automatically cached to speed up subsequent runs.
- Fairness metrics use `gender_proxy` if present in resumes for demo purposes.
- SHAP explanations show token-level importance through perturbation analysis.

## Architecture

```
src/
├── cli/          # Command line interface
├── data/         # Data preprocessing and loading
├── embedding/    # Text encoding with Sentence-Transformers
│   └── cache.py  # Embedding caching system
├── matching/     # Ranking algorithms
│   └── rank.py   # Cosine similarity ranking
├── eval/         # Evaluation metrics
│   ├── ranking.py  # Precision, Recall, MAP, MRR, NDCG, Diversity
│   └── fairness.py # Fairness metrics
├── explain/      # SHAP-based explanations
├── fairness/     # Debiasing algorithms
├── gui/          # Tkinter dashboard interface
└── utils/        # Logging and utility functions
```

## Key Components

- **Embedding Model**: Sentence-Transformers (all-MiniLM-L6-v2)
- **Similarity Matching**: Cosine similarity between job and resume embeddings
- **Evaluation Metrics**: Precision@K, Recall@K, MAP, MRR, NDCG@K, Diversity, and Fairness metrics
- **Caching**: Automatic embedding caching with pickle format
- **Logging**: Structured logging with configurable levels and file output
- **Explainability**: Token-level SHAP explanations via perturbation analysis

