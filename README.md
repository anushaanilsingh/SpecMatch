# SpecMatch: Constraint-Aware Semantic Retrieval for E-Commerce Product Search

SpecMatch is an MSc-level NLP research project investigating whether semantic product retrieval can improve search relevance while preserving explicit user constraints (colour, material, size, brand, compatibility).

## Dataset: WANDS (Wayfair ANNotation Dataset)
- Official repository: https://github.com/wayfair/WANDS
- Contains 42,994 products, 480 queries, and 233,448 relevance annotations (Exact, Partial, Irrelevant).

## Directory Structure
```text
SpecMatch/
│
├── data/
│   ├── raw/            # Pristine original dataset files (product.csv, query.csv, label.csv)
│   ├── processed/      # Cleaned and normalized data
│   └── annotations/    # Constraint annotations and extraction ground truths
│
├── notebooks/          # Exploratory data analysis and experimental prototyping
│
├── src/                # Modular Python source code (data loaders, retrieval, evaluation)
│
├── experiments/        # Experiment configurations, evaluation scripts, and baselines
│
├── outputs/            # Output indices, evaluation metrics, logs, figures
│
├── research/           # Research notes, literature review, dataset analysis reports
│
├── report/             # Final MSc dissertation/report write-up and LaTeX sources
│
├── presentation/       # Presentation slides and visual assets
│
├── requirements.txt    # Project dependencies
├── README.md           # Project documentation
└── .gitignore          # Version control ignore rules
```

## Setup & Environment
The project is configured to run on CPU by default.

### 1. Virtual Environment Setup
```bash
python -m venv .venv
# On Windows PowerShell:
.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. CPU Execution
All retrieval algorithms, transformer encoders, and evaluations are optimized for CPU-first execution.

## Retrieval Baselines & Evaluation Summary

All three retrieval baselines have been fully implemented, executed, and benchmarked on the 480 queries of WANDS:

| Model | Retrieval Type | nDCG@10 | MRR@10 (Exact) | MRR@10 (Any) | Recall@10 (Exact) | Recall@10 (Any) | Judged Coverage@10 | Latency (sec) |
|---|---|---|---|---|---|---|---|---|
| **BM25Okapi** | Lexical | **0.6457** | **0.5469** | 0.8347 | **0.2718** | **0.0567** | **79.02%** | 91.05s |
| **all-MiniLM-L6-v2** | Dense Semantic | 0.5550 | 0.4327 | 0.8087 | 0.1753 | 0.0524 | 71.17% | 7.79s |
| **Hybrid (RRF, k=60)** | Rank Fusion | 0.6224 | 0.5191 | **0.8454** | 0.2689 | 0.0562 | 76.50% | 0.03s |

### Reproducing Baseline Experiments

```powershell
# Set PYTHONPATH and execute from project root:
$env:PYTHONPATH="SpecMatch"

# 1. Lexical Baseline (BM25)
& "SpecMatch\.venv\Scripts\python.exe" "SpecMatch\experiments\01_bm25_baseline.py"

# 2. Dense Semantic Baseline (SentenceTransformers all-MiniLM-L6-v2)
& "SpecMatch\.venv\Scripts\python.exe" "SpecMatch\experiments\02_semantic_baseline.py"

# 3. Hybrid RRF Baseline
& "SpecMatch\.venv\Scripts\python.exe" "SpecMatch\experiments\03_hybrid_baseline.py"

# 4. Constraint-Aware Reranking (Dual-Track Experiment)
& "SpecMatch\.venv\Scripts\python.exe" "SpecMatch\experiments\04_constraint_reranking.py"
```

## Constraint-Aware Reranking Results (Dual-Track)

Soft constraint reranking ($S_{\text{rerank}} = S_{\text{base}} \cdot e^{\lambda \Delta}$) optimizes for explicit user requirements without sacrificing core retrieval quality:

| Model | nDCG@10 | MRR@10 (Exact) | Judged Coverage | CSR@1 (%) | CVR@1 (%) | MRR (Constraint) |
|---|---|---|---|---|---|---|
| **BM25 (Baseline)** | 0.6457 | 0.5469 | 79.02% | 42.02% | 34.45% | 0.5338 |
| **BM25 + Constraint Reranker** | **0.6460** | **0.5515** | 79.02% | **69.75%** | **0.84%** | **0.7094** |
| **Semantic (Baseline)** | 0.5550 | 0.4327 | 71.17% | 38.66% | 34.45% | 0.4813 |
| **Semantic + Constraint Reranker** | 0.5538 | 0.4351 | 71.17% | **65.55%** | **8.40%** | **0.6639** |
| **Hybrid (Baseline)** | 0.6224 | 0.5191 | 76.50% | 35.29% | 42.86% | 0.4949 |
| **Hybrid + Constraint Reranker** | **0.6250** | **0.5258** | 76.50% | **57.14%** | **21.85%** | **0.6557** |

*Definitions:*
- **CSR@1**: Constraint Satisfaction Rate at Rank 1 on constrained queries.
- **CVR@1**: Constraint Violation Rate at Rank 1 (lower is better).
- **MRR (Constraint)**: Mean Reciprocal Rank of the first product satisfying all constraints.

## Comprehensive Research Documentation
- **Consolidated Research Report**: [`research/final_research_consolidation.md`](file:///c:/Users/singh/OneDrive/Desktop/NLP/SpecMatch/research/final_research_consolidation.md)
- **Experimental Audit & Statistical Significance**: [`research/constraint_reranking_audit.md`](file:///c:/Users/singh/OneDrive/Desktop/NLP/SpecMatch/research/constraint_reranking_audit.md)
- **Visual Figures & Analysis**: [`research/figures/`](file:///c:/Users/singh/OneDrive/Desktop/NLP/SpecMatch/research/figures/)




