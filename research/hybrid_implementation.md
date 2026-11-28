# Hybrid Retrieval — Reciprocal Rank Fusion (RRF)

**SpecMatch: Constraint-Aware Semantic Retrieval for E-Commerce Product Search**  
Task 4 Research Report — November 2026

---

## 1. Overview

This document describes the third and final retrieval baseline for the SpecMatch project: a rank-fusion hybrid combining BM25 (lexical) and all-MiniLM-L6-v2 (dense semantic) rankings using **Reciprocal Rank Fusion (RRF)**.

---

## 2. Method

### 2.1 Reciprocal Rank Fusion

RRF (Cormack et al., 2009) combines multiple ranked lists without requiring score normalisation. The standard formulation is:

```
RRF(d) = SUM_r  1 / (k + rank_r(d))
```

where `k` is a smoothing constant and `rank_r(d)` is document d's rank in system r.

For two systems (BM25 and Semantic):

```
RRF(d) = 1 / (60 + rank_BM25(d))  +  1 / (60 + rank_Semantic(d))
```

**Parameter choice:**
- `k = 60` — the standard default from the original paper, widely used in BEIR and MS MARCO benchmarks.
- k=60 reduces the influence of very high rank differences; a document ranked 1st contributes 1/61 ≈ 0.0164 and a document ranked 10th contributes 1/70 ≈ 0.0143.

### 2.2 Fusion Logic

**What is fused:** Ranks (positions 1–10 from each baseline), not raw BM25 scores or cosine similarity values.

**Candidate pool:** Union of products appearing in BM25 top-10 OR Semantic top-10 (up to 20 unique candidates per query).

**Missing ranks:** A product appearing in only one list receives no score contribution from the other (it is not penalised; it simply receives half the theoretical maximum).

**Tie-breaking:** Ascending `product_id` (deterministic, reproducible).

**Top-k returned:** 10 products per query.

### 2.3 Input files

| Input | Path | Format |
|-------|------|--------|
| BM25 results | `outputs/bm25_results.csv` | `query_id, product_id, rank, score` |
| Semantic results | `outputs/semantic_results.csv` | same |

Both files verified unchanged after fusion (row count check: 4,800).

### 2.4 Implementation

**Files created:**
- `src/hybrid_retrieval.py` — fusion module (load, compute_rrf, validate, save)
- `experiments/03_hybrid_baseline.py` — end-to-end experiment script

---

## 3. Evaluation Methodology

Identical to BM25 and Semantic baselines:

| Setting | Value |
|---------|-------|
| Label mapping | Exact=2, Partial=1, Irrelevant=0 |
| Duplicate aggregation | policy='max' |
| Unjudged products | treated as relevance=0 |
| Recall@10 Exact denominator | 379 queries (101 have zero Exact matches, excluded) |
| Evaluation set | All 480 WANDS queries |

---

## 4. Results

### 4.1 Hybrid RRF Metrics

| Metric | Hybrid (RRF) |
|--------|-------------|
| **nDCG@10** | **0.6224** |
| MRR@10 (Exact) | 0.5191 |
| MRR@10 (Any Relevant) | 0.8454 |
| Recall@10 (Exact) | 0.2689 |
| Recall@10 (Any Relevant) | 0.0562 |
| Judged Coverage@10 | 76.50% |
| Queries evaluated | 480 |

### 4.2 Three-Way Comparison

| Metric | BM25 | Semantic | **Hybrid (RRF)** | Hybrid vs BM25 | Hybrid vs Semantic |
|--------|------|----------|-------------------|----------------|-------------------|
| nDCG@10 | **0.6457** | 0.5550 | 0.6224 | −0.0233 | +0.0674 |
| MRR@10 (Exact) | **0.5469** | 0.4327 | 0.5191 | −0.0278 | +0.0864 |
| MRR@10 (Any) | 0.8347 | 0.8087 | **0.8454** | +0.0107 | +0.0367 |
| Recall@10 (Exact) | **0.2718** | 0.1753 | 0.2689 | −0.0029 | +0.0936 |
| Recall@10 (Any) | 0.0567 | 0.0524 | 0.0562 | −0.0005 | +0.0038 |
| Judged Coverage@10 | **79.02%** | 71.17% | 76.50% | −2.52pp | +5.33pp |

> [!NOTE]
> BM25 results (nDCG, MRR Exact, Recall Exact, Coverage) were computed by `01_bm25_baseline.py`. Hybrid metrics are from `03_hybrid_baseline.py` using the same `evaluate_retrieval()` implementation with `policy='max'`.

---

## 5. Analysis

### 5.1 Does Hybrid outperform both baselines?

**No — BM25 is the strongest baseline on WANDS for all primary metrics.**

| Outcome | Queries | % of 480 |
|---------|---------|----------|
| Hybrid beats BOTH baselines | 60 | 12.5% |
| Hybrid between the two | 393 | 81.9% |
| Hybrid worse than BOTH | 27 | 5.6% |

Hybrid exceeds Semantic alone on 56.7% of queries (272/480) and BM25 alone on 32.7% (157/480). RRF is functioning as an averaging operation here, not a synergistic boost.

### 5.2 Where Hybrid gains most (nDCG@10)

| query_id | Hybrid | BM25 | Semantic | Gain vs best |
|----------|--------|------|----------|--------------|
| 480 | 0.6105 | 0.1815 | 0.4162 | +0.1944 |
| 472 | 0.9306 | 0.7788 | 0.7774 | +0.1518 |
| 280 | 0.5541 | 0.3706 | 0.4035 | +0.1506 |
| 360 | 0.4671 | 0.3562 | 0.3558 | +0.1109 |
| 1 | 0.6017 | 0.4584 | 0.5024 | +0.0993 |

Pattern: RRF helps when both baselines retrieve *different* relevant products that together complement one another.

### 5.3 Where Hybrid loses most (nDCG@10)

| query_id | Hybrid | BM25 | Semantic | Loss vs best |
|----------|--------|------|----------|--------------|
| 165 | 0.4749 | **0.6988** | 0.4801 | −0.2239 |
| 458 | 0.3437 | 0.3949 | **0.5353** | −0.1916 |
| 272 | 0.2221 | 0.3012 | **0.4016** | −0.1795 |
| 375 | 0.0636 | **0.2272** | 0.0694 | −0.1635 |
| 79 | 0.2727 | **0.4362** | 0.4362 | −0.1635 |

Pattern: RRF hurts when one baseline has a strongly specialised top-10 (all relevant), but the other introduces irrelevant products that dilute the final ranking.

### 5.4 nDCG@10 Change Summary

- Hybrid vs BM25: **−0.023 nDCG** (hybrid is slightly weaker)
- Hybrid vs Semantic: **+0.067 nDCG** (hybrid substantially improves over semantic)
- MRR@10 (Any Relevant): Hybrid achieves the **highest score (0.8454)** across all three systems — suggesting it promotes at-least-partially-relevant items to rank 1 more reliably.

### 5.5 Judged Coverage

BM25 (79.02%) > Hybrid (76.50%) > Semantic (71.17%).

Hybrid coverage lies between its two inputs: by mixing in some semantic-only candidates (which are more often unjudged), it slightly reduces coverage relative to BM25-only. This confirms the WANDS pool was built with keyword engines.

---

## 6. Why Does BM25 Dominate on WANDS?

Three compounding reasons:

1. **Pool bias:** WANDS relevance labels were collected by pooling BM25-style keyword engines. Products not retrieved by keyword systems were never judged (marked unjudged = 0 in evaluation). Dense retrieval is penalised for retrieving relevant-but-unjudged items.

2. **Constraint blindness in dense models:** `all-MiniLM-L6-v2` encodes queries and products into a 384-dim semantic space. Specific product attributes (colour, material, brand, size) collapse into category-level clusters. A query for "red outdoor dining chairs" retrieves outdoor dining chairs generally, but BM25 matches the exact term "red".

3. **Short queries, long documents:** WANDS queries average 4–6 tokens. BM25 exact-matching over 227-token product documents has a large term recall advantage.

---

## 7. Limitations

- **Top-10 fusion only:** Both baselines retrieve 10 candidates. The union pool is at most 20 items. A wider candidate pool (e.g., top-100 from each) would give RRF more room to rescue complementary relevant items.
- **Equal weight:** Both systems contribute equally to RRF. A weighted RRF (e.g., 2×BM25 + 1×Semantic) has not been explored.
- **k=60 not tuned:** k was not grid-searched on a development set. Smaller k gives more weight to rank-1 items; larger k flattens contributions.
- **Pool bias not corrected:** Results cannot be directly compared to systems trained on unjudged items without de-biasing.

---

## 8. Output Files

| File | Description | Rows |
|------|-------------|------|
| `outputs/hybrid_results.csv` | Hybrid top-10 per query | 4,800 |
| `outputs/baseline_comparison.csv` | 3-system comparison table | 3 |

**hybrid_results.csv columns:** `query_id, product_id, rank, score` (score = RRF value, 8 decimal places).

---

## 9. Rerun Command

```powershell
$env:PYTHONPATH="SpecMatch"; & "SpecMatch\.venv\Scripts\python.exe" "SpecMatch\experiments\03_hybrid_baseline.py"
```

Expected runtime: ~17s (no model loading required; both input files are pre-computed).

---

## 10. References

- Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). *Reciprocal rank fusion outperforms Condorcet and individual rank learning methods.* SIGIR 2009.
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP 2019.
- Reddy, S., et al. (2022). *WANDS: Dataset for Product Search Relevance Assessment.* ECIR 2022.

