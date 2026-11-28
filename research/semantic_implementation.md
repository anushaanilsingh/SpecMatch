# SpecMatch: Dense Semantic Retrieval Baseline Implementation & Evaluation

**Project:** SpecMatch: Constraint-Aware Semantic Retrieval for E-Commerce Product Search  
**Module:** Baseline Dense Semantic Retrieval (`sentence-transformers/all-MiniLM-L6-v2`)  
**Date:** November 2026  
**Status:** Completed & Empirically Validated  

---

## 1. Overview & Research Objective

Following the implementation of the lexical BM25 baseline, the second milestone of **SpecMatch** is to evaluate **dense semantic retrieval** using a pretrained transformer bi-encoder.

The research objective is to test whether continuous vector representations can overcome vocabulary mismatch and synonymy in e-commerce product search (e.g., matching "dino" with "dinosaur", or "reclining armchair" with "recliner"), while systematically tracking where dense semantic search fails to satisfy explicit user constraints (such as color, material, dimensions, and brand).

---

## 2. Model Architecture & Configuration

We employ `sentence-transformers/all-MiniLM-L6-v2`, a compact bi-encoder model fine-tuned on over 1 billion sentence pairs for semantic search:

| Parameter | Specification |
|---|---|
| **Base Architecture** | 6-layer MiniLM (BERT-based transformer encoder) |
| **Embedding Dimension ($d$)** | **384** |
| **Number of Parameters** | 22.7 Million |
| **Max Sequence Length** | 256 tokens |
| **Execution Hardware** | CPU-Only (PyTorch CPU backend with multi-threading) |
| **Fine-tuning** | None (Pretrained zero-shot inference as required) |
| **Normalization** | $L_2$ Normalization enabled ($\|\mathbf{v}\|_2 = 1.0$) |
| **Similarity Metric** | Cosine Similarity (computed via dot product $\mathbf{q} \cdot \mathbf{p}^\top$) |

---

## 3. Product Corpus Encoding & Caching

### 3.1 Corpus Consistency
To ensure a strictly fair and controlled comparison with the BM25 baseline, the semantic retriever encodes the exact same textual representation constructed by [`src/preprocessing.py`](file:///c:/Users/singh/OneDrive/Desktop/NLP/SpecMatch/src/preprocessing.py):
1. `product_name` (high-salience entity title)
2. `category hierarchy` (taxonomy path, slashes converted to whitespace; fallback to `product_class`)
3. `product_features` (semi-structured key-value attributes with colons and hyphens cleaned)
4. `product_description` (marketing text; nulls handled as empty strings)

### 3.2 Offline Embedding Cache
Encoding 42,994 products on a standard laptop CPU took **1,679.84 seconds (~28 minutes)** at an average throughput of 25.6 products/second.
- Embeddings are stored in a compact binary NumPy array:
  - [`outputs/product_embeddings.npy`](file:///c:/Users/singh/OneDrive/Desktop/NLP/SpecMatch/outputs/product_embeddings.npy): Shape `(42994, 384)`, `float32`, size **62.98 MB**.
  - [`outputs/product_embedding_ids.npy`](file:///c:/Users/singh/OneDrive/Desktop/NLP/SpecMatch/outputs/product_embedding_ids.npy): Shape `(42994,)`, `int64`, size **335.89 KB**.
- On subsequent runs, [`src/semantic_retrieval.py`](file:///c:/Users/singh/OneDrive/Desktop/NLP/SpecMatch/src/semantic_retrieval.py) detects the cache, validates matrix dimensions and ID alignment, and loads the entire catalog in **0.039 seconds**, allowing the full benchmark to execute end-to-end in **7.79 seconds**.

---

## 4. Query Retrieval & Ranking

1. **Query Encoding:**
   - All 480 user search queries from `query.csv` were encoded into 384-dimensional $L_2$-normalized vectors in **0.669 seconds** (1.39 ms/query).
2. **Dense Similarity Search:**
   - Because both query and product vectors are $L_2$-normalized, cosine similarity is equivalent to standard matrix multiplication:
     $$\mathbf{S} = \mathbf{Q} \mathbf{P}^\top \in \mathbb{R}^{480 \times 42994}$$
   - Computing all 20,637,120 similarity scores took **0.696 seconds** (1.45 ms/query) on CPU via NumPy vectorization.
3. **Top-$K$ Selection & Deduplication:**
   - For each query, products were sorted in descending order of similarity score.
   - The top 10 products per query were extracted, validated for rank order and uniqueness, and saved to [`outputs/semantic_results.csv`](file:///c:/Users/singh/OneDrive/Desktop/NLP/SpecMatch/outputs/semantic_results.csv) (4,800 rows).

---

## 5. Evaluation Methodology & Comparative Metrics

Evaluation uses the exact same framework as BM25 ([`src/evaluation.py`](file:///c:/Users/singh/OneDrive/Desktop/NLP/SpecMatch/src/evaluation.py)):
- **Relevance Mapping:** $\text{Exact} = 2$, $\text{Partial} = 1$, $\text{Irrelevant} = 0$.
- **Duplicate Label Aggregation:** Standard `policy='max'` (optimistic).
- **Unjudged Handling:** Unjudged items receive score 0 in standard metrics; Judged Coverage @ 10 is reported alongside.
- **Zero-Exact Queries:** The 101 queries without Exact judgements are evaluated with graded nDCG, while Recall@10 (Exact) is computed over the 379 queries with known Exact items.

### Comparison Table: BM25 vs Dense Semantic Retrieval

| Metric | BM25Okapi (Lexical) | all-MiniLM-L6-v2 (Dense Semantic) | $\Delta$ (Semantic vs BM25) |
|---|:---:|:---:|:---:|
| **nDCG@10** | **0.6457** ($\pm 0.3224$) | **0.5550** ($\pm 0.3311$) | **-0.0907 (-14.0%)** |
| **MRR@10 (Exact)** | **0.5469** | **0.4327** | **-0.1142 (-20.9%)** |
| **MRR@10 (Any Relevant)** | **0.8347** | **0.8087** | **-0.0260 (-3.1%)** |
| **Recall@10 (Exact)** | **0.2718** | **0.1753** | **-0.0965 (-35.5%)** |
| **Recall@10 (Any Relevant)**| **0.0567** | **0.0524** | **-0.0043 (-7.6%)** |
| **Judged Coverage @ 10** | **79.02%** | **71.17%** | **-7.85%** |
| **Retrieval Latency (480 Qs)**| 58.90s (122.7 ms/q) | **0.696s (1.45 ms/q)** | **84x Faster** |

*Results saved in [`outputs/baseline_comparison.csv`](file:///c:/Users/singh/OneDrive/Desktop/NLP/SpecMatch/outputs/baseline_comparison.csv).*

---

## 6. Qualitative Error Analysis & Failure Modes

Comparing top retrievals reveals key insights for the SpecMatch project:

1. **Category Blurring & "Near-Miss" Hallucinations:**
   - Query 1: `"smart coffee table"` (Class: Coffee & Cocktail Tables)
     - **BM25 Rank 2:** `smart coffee table with storage` (**Exact**, BM25: 13.04).
     - **Semantic Top 5:**
       - Rank 1: `hearne 2 piece configurable coffee table set` (**Partial**, Sim: 0.6666)
       - Rank 2: `seese wood cocktail table set` (**UNJUDGED**, Sim: 0.6518)
       - Rank 3: `alyssa 2 piece coffee table set` (**Partial**, Sim: 0.6406)
       - Rank 4: `colton coffee table` (**Partial**, Sim: 0.6393)
       - Rank 5: `samons bunching 3 piece coffee table set` (**Partial**, Sim: 0.6389)
     - *Observation:* Dense embeddings strongly captured the general concept of "coffee table sets", but completely washed out the critical feature constraint "smart" (which denotes built-in USB outlets, Bluetooth speakers, or electronic controls).
2. **Entity & Morphology Alignment (`dinosaur`):**
   - Query 2: `"dinosaur"` (Class: Kids Wall Décor)
     - **Semantic Rank 3:** `tyrannosaurus standup` (**Exact**, Sim: 0.5314).
     - *Observation:* Semantic search successfully associated "tyrannosaurus" with "dinosaur" despite zero lexical overlap in the product title, demonstrating the semantic abstraction strength of dense embeddings.
3. **Unjudged Pool Drop:**
   - Dense retrieval retrieves products based on semantic similarity rather than keyword matching. Because the WANDS pooled labels were created with keyword-heavy search engines, dense models retrieve a higher proportion of unjudged items (Judged Coverage dropped from 79.02% to 71.17%). Under standard Cranfield assumptions where unjudged items receive grade 0, this slightly depresses measured nDCG.

---

## 7. Implications for SpecMatch Research

These findings provide strong empirical validation for our core research hypothesis:
- **Lexical BM25** is superior at anchoring exact tokens, product codes, and explicit keywords, but fails when users use synonyms.
- **Dense Semantic Retrieval** provides excellent concept abstraction and blazing inference speeds (1.45 ms/query), but suffers from **constraint blindness**—it collapses specific attributes (like "smart", dimensions, or colors) into general category representations.
- **Next Step:** A hybrid retrieval mechanism combining reciprocal rank fusion (RRF) with constraint-aware re-ranking is directly motivated by these complementary trade-offs.

---

## 8. Execution & Reproducibility Command

To rerun the semantic baseline pipeline using cached embeddings from the workspace root:

```powershell
$env:PYTHONPATH="SpecMatch"; & "SpecMatch\.venv\Scripts\python.exe" "SpecMatch\experiments\02_semantic_baseline.py"
```

Execution takes approximately **7.8 seconds** on standard laptop CPU hardware.
