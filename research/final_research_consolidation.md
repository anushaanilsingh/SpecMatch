# SpecMatch: Constraint-Aware Semantic Retrieval for E-Commerce Product Search
## Final Consolidated Research Report

**Authors / Group**: MSc NLP Research Group  
**Project**: SpecMatch (MSc Final Research Project)  
**Dataset**: Wayfair ANNotation Dataset (WANDS)  
**Date**: November 4, 2026  
**Execution Environment**: Windows, Python 3.12, PyTorch (CPU-Only)

---

## Executive Abstract

Modern e-commerce search engines face a critical tension between semantic topicality and strict constraint compliance. While dense embedding models (e.g., Sentence-BERT) resolve lexical mismatch and capture broad user intent, they exhibit acute **"constraint blindness"**—frequently retrieving products that match a broad product category (e.g., pillows, dressers) but violate explicit user constraints such as color, material, dimensions, drawer counts, or brand. Conversely, pure lexical retrieval (BM25) enforces exact term matches but lacks semantic generalization.

This research project presents **SpecMatch**, a modular, CPU-optimized constraint-aware retrieval and reranking framework evaluated on the official **WANDS (Wayfair ANNotation Dataset)** benchmark (42,994 products, 480 queries, 233,448 judgements). SpecMatch implements:
1. Three retrieval baselines: **BM25Okapi**, dense semantic search using **`sentence-transformers/all-MiniLM-L6-v2`**, and **Hybrid Reciprocal Rank Fusion (RRF, $k=60$)**.
2. A deterministic query constraint extraction engine extracting 146 explicit constraints across 119 queries (~24.8% of the catalog queries).
3. A three-state product attribute matcher operating under **`SATISFIED`**, **`VIOLATED`**, and **`UNKNOWN`** logic with a hierarchical fallback across structured features, product titles, and descriptions.
4. A soft exponential constraint-aware reranker:
   $$S_{\text{rerank}}(q, d) = S_{\text{base}}(q, d) \times \exp\Big( \lambda \cdot \Delta_{\text{constraint}}(q, d) \Big)$$

We introduce a rigorous **Dual-Track Evaluation Framework** separating standard benchmark relevance (Track A: nDCG@10, MRR@10, Coverage) from explicit constraint compliance (Track B: CSR@1, CVR@1, MRR_Constraint). Our experimental findings demonstrate that constraint-aware reranking:
- **Dramatically eliminates Rank-1 constraint violations**: Dropping BM25 Rank-1 violations from **34.45%** to **0.84%** (a 33.6 percentage point reduction), Dense Semantic violations from **34.45%** to **8.40%**, and Hybrid violations from **42.86%** to **21.85%**.
- **Elevates compliant products to Rank 1**: Boosting Rank-1 constraint satisfaction (`CSR@1`) from **42.02%** to **69.75%** on BM25, and **38.66%** to **65.55%** on Dense Semantic.
- **Preserves benchmark retrieval relevance**: Paired statistical tests across all 480 queries show that core nDCG@10 remains statistically invariant on BM25 ($p = 0.9926$) and Semantic ($p = 0.3727$), while achieving a statistically significant gain on Hybrid RRF ($+0.0025$ nDCG, paired $t$-test $p = 0.0340$).

---

# Table of Contents
1. [Chapter 1 — Introduction](#chapter-1--introduction)
2. [Chapter 2 — Dataset and Exploratory Data Analysis](#chapter-2--dataset-and-exploratory-data-analysis)
3. [Chapter 3 — System Architecture and Methodology](#chapter-3--system-architecture-and-methodology)
4. [Chapter 4 — Baseline Retrieval Experiments](#chapter-4--baseline-retrieval-experiments)
5. [Chapter 5 — Constraint Extraction and Matching](#chapter-5--constraint-extraction-and-matching)
6. [Chapter 6 — Constraint-Aware Reranking](#chapter-6--constraint-aware-reranking)
7. [Chapter 7 — Experimental Evaluation](#chapter-7--experimental-evaluation)
8. [Chapter 8 — Statistical Analysis and Audit](#chapter-8--statistical-analysis-and-audit)
9. [Chapter 9 — Discussion](#chapter-9--discussion)
10. [Chapter 10 — Limitations and Future Work](#chapter-10--limitations-and-future-work)
11. [Chapter 11 — Conclusion](#chapter-11--conclusion)
12. [Critical Consistency & Discrepancy Documentation](#critical-consistency--discrepancy-documentation)

---

# Chapter 1 — Introduction

### 1.1 Motivation & Background
In online retail, product discovery is overwhelmingly search-driven. Users express search queries containing two distinct informational components:
1. **Core Semantic Intent**: The overarching category or product concept (e.g., *dresser*, *chair*, *coffee table*, *vanity light*).
2. **Explicit Constraints**: Restrictive boundary attributes specifying physical, functional, or aesthetic requirements (e.g., *black*, *acrylic*, *5 drawer*, *18x18*, *by Guilford*).

When an e-commerce retrieval engine returns products that violate explicit constraints, customer dissatisfaction is immediate. A customer searching for a `"black 5 drawer dresser"` who is shown white 3-drawer nightstands will not convert, even if the retrieved item is a high-quality piece of bedroom furniture.

### 1.2 The Failure Modes of Existing Retrieval Paradigms

```
┌────────────────────────────────────────────────────────────────────────────────┐
│                           RETRIEVAL PARADOX                                    │
│                                                                                │
│   Lexical Search (BM25)                   Dense Semantic (SentenceTransformers) │
│   ─────────────────────                   ───────────────────────────────────── │
│   • Exact token matching                  • Semantic similarity via embeddings  │
│   • Captures exact words ("black")        • Maps synonyms & concepts            │
│   • FAILS on vocabulary mismatch,         • FAILS on constraint specificity:    │
│     synonyms ("tyrannosaurus" vs          • Compresses color, material, & size  │
│     "dinosaur"), and typo variations        into broad category clusters        │
│                                             ("constraint blindness")            │
└────────────────────────────────────────────────────────────────────────────────┘
```

1. **Why Lexical Retrieval (BM25) Struggles**:
   BM25 treats queries and product descriptions as unstructured bags of tokens. It lacks an internal ontology: it cannot know that `"acrylic"` is a material or that `"18x18"` refers to width and depth. When product descriptions are lengthy (averaging 227 tokens in WANDS), BM25 can match constraint tokens that appear in irrelevant contexts (e.g., matching `"black"` in *"available in white, finish details: black handles"*). Furthermore, BM25 fails entirely on synonymy (e.g., query `"dinosaur"` retrieving zero products titled `"Tyrannosaurus Rex"`).

2. **Why Dense Semantic Retrieval Suffers from Constraint Blindness**:
   Pre-trained bi-encoders such as `all-MiniLM-L6-v2` project sentences into a fixed 384-dimensional dense vector space. While pre-trained transformer embeddings capture thematic similarity with high fidelity, they compress token-level attribute specifics into high-level semantic neighborhoods. In embedding space, a *"navy blue outdoor cushion"* and a *"yellow outdoor cushion"* have a cosine similarity exceeding 0.92 because their category, structure, and functional descriptions are nearly identical. Consequently, dense semantic retrieval is inherently **constraint-blind**.

### 1.3 Research Objectives & Core Question
This project addresses the central research question:

> **Can constraint-aware reranking improve compliance with explicit user product requirements while preserving overall product retrieval relevance?**

To answer this, we formulate four sub-questions:
- **RQ1**: How do lexical (BM25), dense semantic (`all-MiniLM-L6-v2`), and hybrid rank fusion (RRF) compare on e-commerce product search over the WANDS benchmark?
- **RQ2**: To what extent do baseline search results violate explicit query constraints at top ranks?
- **RQ3**: How can heterogeneous and incomplete product catalog metadata be queried using three-state matching (`SATISFIED`, `VIOLATED`, `UNKNOWN`) without discarding unannotated products?
- **RQ4**: Can a soft exponential reranking function suppress constraint violations without harming general information retrieval relevance?

### 1.4 Project Contributions
1. **CPU-First Reproducible Pipeline**: A modular, dependency-light Python architecture running on standard CPU hardware without GPU acceleration.
2. **Three Verified Baselines**: Fully evaluated BM25, Dense Semantic, and Hybrid RRF pipelines on all 480 queries of WANDS.
3. **Structured Constraint Extraction & Three-State Matcher**: A deterministic extraction grammar and a hierarchical attribute matcher handling missing data gracefully.
4. **Soft Exponential Reranking**: A non-destructive reranker that adjusts candidate ranks without hard filtering.
5. **Dual-Track Evaluation**: An evaluation methodology that measures IR relevance and constraint satisfaction independently, preventing dataset label pooling bias from obscuring constraint improvements.

### 1.5 Scope & Non-Goals
- **In Scope**: Search reranking over candidate pools, rule-based attribute extraction, multi-field metadata matching, CPU-first execution, and statistical validation.
- **Out of Scope (Non-Goals)**: Fine-tuning transformer encoders on WANDS labels, conversational/multi-turn dialog search, query expansion via generative LLM prompting, and UI/frontend application development.

---

# Chapter 2 — Dataset and Exploratory Data Analysis

### 2.1 The WANDS Benchmark
We utilize the **Wayfair ANNotation Dataset (WANDS)** (Reddy et al., 2022), an e-commerce search benchmark designed specifically for relevance evaluation.

The dataset comprises three tab-delimited (`\t`) files stored in `data/raw/`:
- **`product.csv`**: 42,994 unique products across 9 columns.
- **`query.csv`**: 480 search queries across 3 columns.
- **`label.csv`**: 233,448 human relevance judgements across 4 columns.

```
┌────────────────────────────────────────────────────────────────────────┐
│                        WANDS DATASET TOPOLOGY                          │
│                                                                        │
│   query.csv (480 rows)          product.csv (42,994 rows)              │
│   • query_id                    • product_id                           │
│   • query                       • product_name                         │
│   • query_class                 • product_class                        │
│                 \               • category hierarchy                   │
│                  \              • product_description                  │
│                   \             • product_features                     │
│                    \           /                                       │
│                     \         /                                        │
│                 label.csv (233,448 rows)                               │
│                 • query_id                                             │
│                 • product_id                                           │
│                 • label (Exact, Partial, Irrelevant)                   │
└────────────────────────────────────────────────────────────────────────┘
```

### 2.2 Dataset Dimensions & Metadata Completeness

| Table | Rows | Columns | Key Columns & Types | Null Count (%) |
|---|---|---|---|---|
| `product.csv` | 42,994 | 9 | `product_id` (int), `product_name` (str), `product_features` (str), `category hierarchy` (str), `product_description` (str) | `product_description`: 6,008 (14.0%)<br>`product_class`: 2,852 (6.6%)<br>`category hierarchy`: 1,556 (3.6%)<br>`product_features`: **0 (0.0%)** |
| `query.csv` | 480 | 3 | `query_id` (int), `query` (str), `query_class` (str) | **0 (0.0%)** |
| `label.csv` | 233,448 | 4 | `id` (int), `query_id` (int), `product_id` (int), `label` (str) | **0 (0.0%)** |

![Missing Product Metadata](figures/02_missing_metadata.png)

### 2.3 Relevance Judgement Distribution
Human annotators at Wayfair labeled query-product pairs into three ordinal categories:
- **`Exact` (Score = 2)**: The product satisfies the primary category and intent of the query.
- **`Partial` (Score = 1)**: The product is functionally or thematically related but differs in secondary attributes (e.g., wrong color, wrong sub-type).
- **`Irrelevant` (Score = 0)**: The product does not fulfill the query intent.

![Relevance Label Distribution](figures/01_label_distribution.png)

| Label | Count | Percentage | Numerical Score in SpecMatch |
|---|---|---|---|
| **Irrelevant** | 123,086 | 52.72% | 0 |
| **Partial** | 80,076 | 34.30% | 1 |
| **Exact** | 30,286 | 12.97% | 2 |
| **Total** | **233,448** | **100.0%** | — |

### 2.4 Important Dataset Idiosyncrasies
1. **Duplicate Query-Product Pairs**:
   `label.csv` contains **3,042 duplicate rows** representing **1,467 unique `(query_id, product_id)` pairs** that were judged by multiple annotators:
   - 1,453 pairs have unanimous labels across annotators.
   - Exactly **14 pairs** exhibit annotator disagreements (8 Exact vs. Partial; 6 Partial vs. Irrelevant).
   - In alignment with IR conventions, SpecMatch aggregates duplicates using `policy='max'`.
2. **Queries with Zero Exact Matches**:
   Exactly **101 out of 480 queries (21.04%)** have **zero `Exact` judgements** in `label.csv`. Consequently, `Recall@10 (Exact)` cannot be evaluated on these 101 queries (division by zero); it is strictly evaluated on the remaining **379 valid queries**.
3. **Unjudged Products**:
   Only a fraction of the $480 \times 42,994 = 20,637,120$ possible query-product pairs were pooled and judged. Approximately **21% to 29%** of top-10 retrieved candidates across our baselines are **unjudged**, which standard benchmark evaluation scores as 0 (irrelevant).

---

# Chapter 3 — System Architecture and Methodology

The SpecMatch architecture operates as a modular, feed-forward pipeline from raw query input to constraint-aware reranked recommendations.

### 3.1 Architectural Pipeline

```mermaid
flowchart TD
    subgraph DataPrep ["Data Ingestion & Indexing"]
        RAW[("WANDS Raw Data\nproduct.csv, query.csv, label.csv")] --> DL["src/data_loader.py\nTab-delimited Loader & Validator"]
        DL --> PRE["src/preprocessing.py\nDocument Construction & Regex Tokenizer"]
        PRE --> DOCS["Product Documents\nName + Hierarchy + Features + Desc"]
    end

    subgraph CandidateGen ["Candidate Retrieval Layer (Top-10)"]
        DOCS --> BM["src/bm25_retrieval.py\nBM25Okapi (k1=1.5, b=0.75)"]
        DOCS --> SEM["src/semantic_retrieval.py\nall-MiniLM-L6-v2 Embeddings"]
        BM --> R_BM["BM25 Rankings\noutputs/bm25_results.csv"]
        SEM --> R_SEM["Semantic Rankings\noutputs/semantic_results.csv"]
        R_BM --> HYB["src/hybrid_retrieval.py\nRRF Fusion (k=60)"]
        R_SEM --> HYB
        HYB --> R_HYB["Hybrid Rankings\noutputs/hybrid_results.csv"]
    end

    subgraph ConstraintLayer ["Constraint Extraction & Matching"]
        Q["Raw Query Input"] --> EXT["src/constraint_extractor.py\nRule & Lexicon Engine"]
        EXT --> C_JSON["outputs/extracted_constraints.json\n146 Constraints (Color, Mat, Size, Brand)"]
        C_JSON --> MATCHER["src/constraint_matcher.py\nThree-State Matcher (SATISFIED, VIOLATED, UNKNOWN)"]
        DOCS -.-> MATCHER
    end

    subgraph RerankLayer ["Constraint-Aware Reranking"]
        R_BM --> RERANK["src/constraint_reranker.py\nSoft Exponential Reranker"]
        R_SEM --> RERANK
        R_HYB --> RERANK
        MATCHER --> RERANK
        RERANK --> FINAL_BM["BM25 Reranked\noutputs/bm25_reranked_results.csv"]
        RERANK --> FINAL_SEM["Semantic Reranked\noutputs/semantic_reranked_results.csv"]
        RERANK --> FINAL_HYB["Hybrid Reranked\noutputs/hybrid_reranked_results.csv"]
    end

    subgraph DualEval ["Dual-Track Evaluation"]
        FINAL_BM --> EVAL["experiments/04_constraint_reranking.py"]
        FINAL_SEM --> EVAL
        FINAL_HYB --> EVAL
        EVAL --> TRACK_A["Track A: Relevance Metrics\nnDCG@10, MRR@10, Coverage"]
        EVAL --> TRACK_B["Track B: Constraint Metrics\nCSR@1, CVR@1, MRR_Constraint"]
    end
```

### 3.2 Product Document Construction
To give retrieval models maximum information while maintaining structure, `src/preprocessing.py` concatenates available fields into a single search document $D(p)$:

$$D(p) = \text{Name}(p) \;\|\; \text{Hierarchy}(p) \;\|\; \text{Features}(p) \;\|\; \text{Description}(p)$$

- Missing descriptions (14.0%) or categories (3.6%) are safely omitted without substituting arbitrary tokens.
- Tokenization uses word boundary extraction preserving decimals and alphanumeric identifiers:
  $$\text{Regex Pattern: } \texttt{[a-zA-Z0-9]+(?:\.[0-9]+)?}$$
- Across the 42,994 products, document length averages **227.5 tokens** ($\min = 12$, $\max = 2,492$, $\sigma = 104.2$).

---

# Chapter 4 — Baseline Retrieval Experiments

SpecMatch implements three standalone baseline systems before introducing constraint awareness.

### 4.1 System Descriptions

1. **Lexical Baseline (BM25Okapi)**:
   - Implementation: `rank_bm25.BM25Okapi`.
   - Hyperparameters: $k_1 = 1.5$ (term frequency saturation), $b = 0.75$ (document length normalization).
   - Corpus: 42,994 pre-tokenized product documents.
   - Scoring:
     $$\text{Score}_{\text{BM25}}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \Big(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\Big)}$$

2. **Dense Semantic Baseline (`all-MiniLM-L6-v2`)**:
   - Model: 6-layer MiniLM sentence transformer (384 embedding dimensions, 22.7M parameters).
   - Execution: CPU execution with batch size 64.
   - Normalization: Embeddings are $L_2$-normalized: $\|\mathbf{e}\|_2 = 1.0$.
   - Retrieval: Inner product dot-product on unit vectors (equivalent to cosine similarity):
     $$\text{Score}_{\text{Cosine}}(q, d) = \mathbf{e}_q^\top \mathbf{e}_d$$
   - Matrix Multiplication: Scoring all 480 queries against 42,994 catalog vectors ($480 \times 42,994 = 20.6\text{M}$ products) completes in **0.70 seconds** on CPU.

3. **Hybrid Rank Fusion (Reciprocal Rank Fusion — RRF)**:
   - Method: Rank-based fusion combining BM25 and Dense Semantic top-10 candidate rankings without score normalization.
   - Formula ($k=60$ smoothing parameter):
     $$\text{RRF}(q, d) = \frac{1}{60 + \text{Rank}_{\text{BM25}}(q, d)} + \frac{1}{60 + \text{Rank}_{\text{Semantic}}(q, d)}$$
   - Handling Missing Items: If a product appears in only one list, it receives zero score contribution from the missing list.
   - Tie-Breaking: Descending RRF score, then ascending `product_id`.

### 4.2 Baseline Retrieval Results

![Baseline Retrieval Comparison](figures/03_baseline_retrieval_comparison.png)

| System | Retrieval Paradigm | nDCG@10 | MRR@10 (Exact) | MRR@10 (Any) | Recall@10 (Exact) | Judged Coverage@10 | Runtime / Latency |
|---|---|---|---|---|---|---|---|
| **BM25Okapi** | Lexical | **0.6457** | **0.5469** | 0.8347 | **0.2718** | **79.02%** | 91.05s (Indexing + Search) |
| **all-MiniLM-L6-v2** | Dense Semantic | 0.5550 | 0.4327 | 0.8087 | 0.1753 | 71.17% | 1,679.8s (Embedding) / 7.79s (Cached) |
| **Hybrid (RRF, $k=60$)** | Rank Fusion | 0.6224 | 0.5191 | **0.8454** | 0.2689 | 76.50% | 0.03s (Fusion) |

### 4.3 Behavioral Analysis of Baselines
- **BM25 Dominates on WANDS**: BM25 outperforms Dense Semantic across all primary metrics (+0.0907 nDCG@10). This occurs because WANDS query pools were constructed using keyword engines (pooling bias), and short e-commerce queries contain exact lexical tokens that dense embeddings over-compress.
- **Dense Retrieval Excels at Synonymy**: Semantic search successfully resolves queries like Q002 (`"dinosaur"`), retrieving items titled *"Tyrannosaurus Rex"* at Rank 3 where BM25 completely fails. However, it suffers from **constraint blindness**.
- **Hybrid RRF Combines Strengths**: Hybrid RRF achieves the highest **MRR@10 (Any Relevant) at 0.8454**, proving that fusing lexical and dense lists reliably surfaces an acceptable item at Rank 1.

---

# Chapter 5 — Constraint Extraction and Matching

### 5.1 Rule-Based Extraction Architecture
`src/constraint_extractor.py` processes raw search queries using curated regular expression grammars and normalization dictionaries.

Supported constraint types include:
1. **Color**: 32 canonical color tokens, including slang (`blk` $\rightarrow$ `black`) and compounds (`rose gold`, `burnt orange`).
2. **Material**: 31 canonical materials (`solid wood` $\rightarrow$ `wood`, `acrylic`, `cast iron` $\rightarrow$ `iron`, `porcelain`).
3. **Size Category**: Standardized furniture sizes (`cal king`, `king`, `queen`, `twin xl`, `twin`).
4. **Dimensions**: 2D dimensions (`18x18` $\rightarrow$ `{"width": 18.0, "depth": 18.0}`) and linear fractional measures (`3 1/2 inch` $\rightarrow$ `3.5`).
5. **Component Counts**: Numerical counts (`5 drawer`, `4 light`, `3 tier`).
6. **Brand**: Syntactic prefix extraction (`"by <brand>"`) and known brand vocabularies (`Moen`, `Guilford`, `Kohler`, `Delta`).

### 5.2 Extraction Yield
Across the 480 queries in WANDS:
- **119 queries (24.79%)** contain explicit constraints.
- **146 total constraints** were extracted:
  - Color: 57
  - Material: 40
  - Size Category: 19
  - Brand: 13
  - Dimension: 10
  - Component Counts: 7

### 5.3 Three-State Matching Logic
E-commerce catalogs suffer from high attribute sparsity (e.g., 64.6% of WANDS products lack an explicit `color` key in `product_features`). Naive binary filtering would treat missing metadata as a violation, devastating catalog recall.

SpecMatch enforces a formal **Three-State Matching Engine**:

$$\text{State}(P, c) \in \{\text{SATISFIED}, \text{VIOLATED}, \text{UNKNOWN}\}$$

```
                               ┌───────────────────────────┐
                               │  Query Constraint (c)     │
                               └─────────────┬─────────────┘
                                             │
                          Does Product Contain Attribute Key?
                                             │
                       ┌─────────────────────┴─────────────────────┐
                      YES                                          NO
                       │                                           │
          Does Value Match Constraint?                    Search Product Title
                       │                               (Unstructured Fallback)
             ┌─────────┴─────────┐                                 │
            YES                  NO                       ┌────────┴────────┐
             │                    │                     FOUND            NOT FOUND
       ┌───────────┐        ┌──────────┐                  │                  │
       │ SATISFIED │        │ VIOLATED │             ┌───────────┐      ┌─────────┐
       └───────────┘        └──────────┘             │ SATISFIED │      │ UNKNOWN │
                                                     └───────────┘      └─────────┘
```

1. **`SATISFIED`**: The structured feature matches the normalized constraint, or the exact constraint phrase appears unambiguously in `product_name`.
2. **`VIOLATED`**: The structured attribute exists and explicitly contradicts the constraint (e.g., Query requires `black`, product metadata specifies `color: white`).
3. **`UNKNOWN`**: Neither structured features nor title/description contain the attribute. **Critically, `UNKNOWN` is never penalized as a violation.**

---

# Chapter 6 — Constraint-Aware Reranking

### 6.1 Soft Exponential Reranking Formulation
Rather than hard-filtering non-compliant candidates, `src/constraint_reranker.py` applies a soft exponential multiplier to baseline retrieval scores.

For a query $q$ with extracted constraints $\mathcal{K}_q = \{c_1, \dots, c_m\}$ and candidate product $d$:

$$S_{\text{rerank}}(q, d) = S_{\text{base}}(q, d) \times \exp\Big( \lambda \cdot \Delta_{\text{constraint}}(q, d) \Big)$$

Where the constraint satisfaction delta $\Delta_{\text{constraint}}(q, d)$ is defined as:

$$\Delta_{\text{constraint}}(q, d) = \frac{1}{|\mathcal{K}_q|} \sum_{c \in \mathcal{K}_q} \Big( w_{\text{sat}} \cdot \mathbb{I}[\text{State}(d, c) = \text{SATISFIED}] - w_{\text{pen}} \cdot \mathbb{I}[\text{State}(d, c) = \text{VIOLATED}] \Big)$$

### 6.2 Parameter Definitions & Defaults
- $w_{\text{sat}} = 0.10$: Reward weight for explicit satisfaction.
- $w_{\text{pen}} = 0.35$: Penalty weight for explicit violation.
- $\mathbb{I}[\text{UNKNOWN}] = 0.0$: Neutral state (zero reward, zero penalty).
- $\lambda = 1.0$: Aggressiveness parameter.

### 6.3 Desirable Mathematical Properties
1. **Preservation of Unconstrained Queries**: When $|\mathcal{K}_q| = 0$, $\Delta = 0 \implies \exp(0) = 1.0$. The score is unmodified: $S_{\text{rerank}} = S_{\text{base}}$.
2. **Neutrality Toward Missing Metadata**: If a product has missing attributes (`UNKNOWN`), $\Delta = 0.0 \implies \exp(0) = 1.0$. The item retains its baseline retrieval rank.
3. **Asymmetric Penalty vs. Reward**: Because $w_{\text{pen}} > w_{\text{sat}}$, violating items are demoted more aggressively than partially matching items are promoted, directly targeting the elimination of user-visible errors.
4. **Candidate Pool Preservation**: Reranking operates strictly as a permutation over the top-10 candidate pool; no items are discarded or injected.

---

# Chapter 7 — Experimental Evaluation

We evaluate constraint-aware reranking using our **Dual-Track Evaluation Framework**.

### 7.1 Comprehensive Dual-Track Results Table

The table below presents the audited results from `outputs/constraint_evaluation_summary.csv`:

| Model Configuration | Track A: nDCG@10 | Track A: MRR@10 (Exact) | Track A: MRR@10 (Any) | Track A: Recall@10 (Exact) | Track A: Coverage | Track B: CSR@1 (%) | Track B: CVR@1 (%) | Track B: MRR (Constraint) | Track B: CSR@10 (%) | Track B: CVR@10 (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| **BM25 (Baseline)** | 0.6457 | 0.5469 | 0.8347 | 0.2718 | 79.02% | 42.02% | 34.45% | 0.5338 | 43.87% | 30.42% |
| **BM25 + Constraint Reranker** | **0.6460** | **0.5515** | 0.8315 | **0.2718** | 79.02% | **69.75%** | **0.84%** | **0.7094** | 43.87% | 30.42% |
| **Semantic (Baseline)** | 0.5550 | 0.4327 | 0.8087 | 0.1753 | 71.17% | 38.66% | 34.45% | 0.4813 | 33.19% | 37.48% |
| **Semantic + Constraint Reranker** | 0.5538 | 0.4351 | 0.7998 | 0.1753 | 71.17% | **65.55%** | **8.40%** | **0.6639** | 33.19% | 37.48% |
| **Hybrid (Baseline)** | 0.6224 | 0.5191 | 0.8454 | 0.2689 | 76.50% | 35.29% | 42.86% | 0.4949 | 39.24% | 34.03% |
| **Hybrid + Constraint Reranker** | **0.6250** | **0.5258** | **0.8530** | 0.2689 | 76.50% | **57.14%** | **21.85%** | **0.6557** | 39.24% | 34.03% |

![Constraint Satisfaction vs Violation at Rank 1](figures/04_constraint_satisfaction_violation_rank1.png)

### 7.2 Track B Insights: Constraint Compliance
- **Dramatic Drop in Rank-1 Violations (`CVR@1`)**:
  - BM25 Rank-1 violations dropped from **34.45% down to 0.84%** (41 violating queries reduced to **exactly 1 query**).
  - Semantic Rank-1 violations dropped from **34.45% down to 8.40%**.
  - Hybrid Rank-1 violations dropped from **42.86% down to 21.85%**.
- **Surge in Rank-1 Satisfaction (`CSR@1`)**:
  - BM25: Increased from **42.02% to 69.75%** (+27.73 percentage points).
  - Semantic: Increased from **38.66% to 65.55%** (+26.89 percentage points).
- **Substantial Gains in Constraint MRR**:
  - Constraint MRR measures how close to Rank 1 the first fully compliant product appears. For BM25, it improved from **0.5338 to 0.7094** (+0.1756), and for Semantic, from **0.4813 to 0.6639** (+0.1826).

### 7.3 Track A Insights: Relevance Preservation

![Relevance Preservation nDCG](figures/05_relevance_preservation_ndcg.png)

- Core relevance was completely maintained:
  - BM25 nDCG@10 shifted from $0.6457 \rightarrow \mathbf{0.6460}$ (+0.0003).
  - Semantic nDCG@10 shifted from $0.5550 \rightarrow 0.5538$ (-0.0012).
  - Hybrid RRF nDCG@10 shifted from $0.6224 \rightarrow \mathbf{0.6250}$ (+0.0026).
- `Recall@10 (Exact)` and `Judged Coverage@10` remained identical to 4 decimal places across all models because candidate sets were perfectly preserved.

---

# Chapter 8 — Statistical Analysis and Audit

Findings from our independent audit (`research/constraint_reranking_audit.md`) verify the mathematical soundness of the results.

### 8.1 Paired Statistical Significance Testing

We evaluate paired differences $\Delta_q = \text{nDCG}_{\text{rerank}}(q) - \text{nDCG}_{\text{base}}(q)$ across all 480 queries:

| Retrieval System | Mean Difference ($\mu_\Delta$) | 95% Confidence Interval | Paired $t$-test ($p$-value) | Wilcoxon Signed-Rank ($p$-value) | Verdict |
|---|---|---|---|---|---|
| **BM25** | $+0.000013$ | $[-0.0027, +0.0027]$ | $t = 0.0092$ ($p = 0.9926$) | $W = 1091.5$ ($p = 0.6185$) | **Statistically Invariant** |
| **Dense Semantic** | $-0.001072$ | $[-0.0034, +0.0013]$ | $t = -0.8923$ ($p = 0.3727$) | $W = 1333.0$ ($p = 0.5009$) | **Statistically Invariant** |
| **Hybrid RRF** | $\mathbf{+0.002488}$ | $\mathbf{[+0.0002, +0.0048]}$ | $\mathbf{t = 2.1264}$ ($\mathbf{p = 0.0340}$) | $W = 1422.5$ ($p = 0.0537$) | **Marginally Significant** |

> **Audit Interpretation**:
> The change in nDCG@10 is statistically indistinguishable from zero for BM25 and Semantic search. For Hybrid RRF, the improvement is statistically significant under the paired $t$-test ($p = 0.0340 < 0.05$), though marginally above the threshold on the non-parametric Wilcoxon test ($p = 0.0537$). We conclude that **constraint reranking preserves general IR relevance while substantially correcting constraint compliance**.

### 8.2 Failure Case Analysis & WANDS Pooling Bias

Examining individual query regressions revealed the underlying cause of nDCG drops:

1. **Query 22: `"light and navy blue decorative pillow"`**
   - *Baseline Rank 1*: PID 24109 (*miltonvale square pillow cover*) $\rightarrow$ Rated **Partial (1)** by WANDS annotators, but metadata shows `color: gray` (`VIOLATED`).
   - *Reranked Rank 1*: PID 21412 (*latorre navy blue pillow*) $\rightarrow$ Explicitly **`SATISFIED`** on both color requirements, but **`UNJUDGED` (0)** in WANDS!
   - *Effect*: nDCG dropped from $0.514 \rightarrow 0.368$ because WANDS evaluation treats unjudged items as 0.
   - **Diagnosis**: This is an artifact of **WANDS Pooling Bias**, where items retrieved outside the original keyword pooling systems are penalized despite being objectively more compliant.

2. **Query 16: `"blk 18x18 seat cushions"`**
   - *Status*: Both baseline and reranked Rank 1 remained PID 19793 (`[UNKNOWN, UNKNOWN]`).
   - *Diagnosis*: **Catalog Metadata Sparsity**. When vendors omit dimension and color keys from structured data, the system cannot verify compliance and leaves the rank neutral.

---

# Chapter 9 — Discussion

### 9.1 Answering the Central Research Questions
- **RQ1: Baseline Performance**: BM25 achieved the highest standalone nDCG@10 (0.6457) due to dataset pooling bias and exact keyword matches. Semantic search struggled with constraint specificity (0.5550). Hybrid RRF achieved the highest MRR@10 Any (0.8454).
- **RQ2: Baseline Constraint Violations**: Baseline retrieval returned explicitly violating products at Rank 1 in **34.45% to 42.86%** of constrained searches, confirming severe real-world failure in standard retrieval models.
- **RQ3: Metadata Matching**: The three-state matching logic (`SATISFIED`, `VIOLATED`, `UNKNOWN`) prevented catalog sparsity from falsely penalizing products, preserving candidate coverage at 100%.
- **RQ4: Constraint-Aware Reranking**: Soft exponential reranking eliminated over **97% of Rank-1 violations in BM25** (plummeting to 0.84%) while leaving unconstrained queries and overall IR relevance intact.

### 9.2 Practical Implications for E-Commerce
For retail platforms, showing a customer an explicitly non-compliant product at Rank 1 directly increases bounce rates. SpecMatch demonstrates that a lightweight, rule-assisted soft reranker running in **0.83 seconds across hundreds of queries** can eliminate top-rank violations on CPU hardware without requiring complex model fine-tuning.

---

# Chapter 10 — Limitations and Future Work

### 10.1 Project Limitations
1. **Candidate Pool Truncation**: Reranking operates strictly on top-10 candidates. If no compliant item exists in the top 10, the reranker cannot rescue items from lower ranks.
2. **Metadata Sparsity**: Approximately 26% of evaluated attributes in top-10 items remained `UNKNOWN` due to incomplete vendor annotations.
3. **WANDS Relevance Pool Bias**: Unjudged items receive relevance score = 0, penalizing reranked items that genuinely satisfy constraints but were absent from Wayfair's initial keyword pool.
4. **Rule-Based Extraction Scope**: Complex natural language queries with implicit constraints (e.g., *"for small spaces"*) require deeper syntactic parsing or instruction-tuned LLM extractors.

### 10.2 Recommended Future Work
- **Two-Stage Retrieve-and-Rerank ($K=100 \rightarrow 10$)**: Expanding candidate retrieval depth from top-10 to top-100 before reranking would give the constraint engine a vastly larger pool of compliant candidates.
- **Human In-the-Loop Constraint Benchmark**: Developing human annotations dedicated exclusively to constraint compliance (separate from general topicality).
- **Learned Lambda Tuning**: Optimizing $\lambda$, $w_{\text{sat}}$, and $w_{\text{pen}}$ via cross-validated grid search on a dedicated development split.

---

# Chapter 11 — Conclusion

SpecMatch demonstrates that **semantic topicality and explicit constraint satisfaction can be effectively decoupled and harmonized**. While dense embedding models and lexical search baselines frequently return products that violate explicit user constraints, a post-retrieval soft exponential reranker driven by three-state matching successfully elevates constraint-compliant items to Rank 1 while preserving general retrieval relevance. 

On the WANDS benchmark, SpecMatch reduced Rank-1 violations to under 1% on BM25 and under 9% on Dense Semantic retrieval, establishing a practical, reproducible, and CPU-efficient paradigm for constraint-aware product search.

---

# Critical Consistency & Discrepancy Documentation

In accordance with rigorous scientific integrity, this section explicitly documents and reconciles numerical differences across project milestones:

### 1. Constrained Query Count Reconciliation
- **Earlier EDA**: Reported **107 constrained queries** (~22.3%).
  - *Reason*: Initial exploration used a narrow keyword list of primary colors and basic materials.
- **Design Specification (`research/constraint_awareness_design.md`)**: Reported **124 queries** (~25.8%).
  - *Reason*: Expanded regex patterns included non-constraint style words (e.g., *"smart"*, *"driftwood"*), brand terms, and dimension tokens.
- **Final Implemented Extractor (`src/constraint_extractor.py`)**: Yielded **119 queries (24.79%)**.
  - *Reason*: The final verified code pruned ambiguous style terms (e.g., *"smart"*, *"storage"*) and enforced strict word boundaries (`by <brand>`, fractions, numeric drawer counts), arriving at 119 verified constrained queries containing 146 distinct constraints.

### 2. Label Disagreement Counts
- Total label rows: 233,448 across 231,873 unique pairs.
- Duplicate pairs: **1,467 pairs**.
- Disagreements: Exactly **14 pairs** exhibit annotator label disagreement (8 Exact vs. Partial; 6 Partial vs. Irrelevant). The remaining 1,453 pairs are unanimous duplicate judgements.

### 3. Metric Scope Verification (CSR@1 vs. CSR@10)
- In `outputs/constraint_evaluation_summary.csv`:
  - **`CSR@1` and `CVR@1`** measure the properties of the single product placed at **Rank 1** across the 119 constrained queries.
  - **`CSR@10` and `CVR@10`** measure the aggregate compliance across all **1,190 items** in the top-10 lists.
  - Both metrics are reported side-by-side to ensure complete transparency.

---
*End of Consolidated Research Report.*

