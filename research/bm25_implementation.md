# SpecMatch: BM25 Retrieval Baseline Implementation & Evaluation

**Project:** SpecMatch: Constraint-Aware Semantic Retrieval for E-Commerce Product Search  
**Module:** Baseline Retrieval (BM25Okapi)  
**Date:** November 2026  
**Status:** Completed & Empirically Validated  

---

## 1. Overview & Research Objective

To establish a competitive, reproducible, and lightweight baseline for product retrieval on the Wayfair ANNotation Dataset (WANDS), we implemented **Okapi BM25** (`BM25Okapi`) operating directly on CPU.

Our primary goal is to benchmark how well term-frequency/inverse-document-frequency lexical matching retrieves relevant products and respects explicit attribute constraints prior to introducing dense semantic encoders or constraint-aware hybrid filters.

---

## 2. Corpus Formulation & Preprocessing

### 2.1 Product Fields Used
To create a rich, searchable lexical representation for each of the 42,994 products in `product.csv`, we combined four fields:

1. **`product_name`**: The primary title containing high-salience product keywords, brand identifiers, and primary categories.
2. **`category hierarchy`**: The multi-tiered taxonomic path (e.g. `Furniture / Bedroom Furniture / Beds & Headboards / Beds / Twin Beds`), falling back to `product_class` when hierarchy is null (3.62% of catalog). Delimiters (`/`, `&`) are replaced with whitespace.
3. **`product_features`**: Semi-structured key-value specifications. In WANDS, this column is **100% populated** across all 42,994 products and contains 7,962 distinct feature keys. Key-value pairs (`key : value|...`) are parsed by replacing hyphens and colons with spaces (e.g., `woodspecies : acacia` -> `woodspecies acacia`, `overallwidth-sidetoside:64.7` -> `overallwidth sidetoside 64.7`), ensuring that attribute names, values, colors, materials, and numerical dimensions are fully indexable.
4. **`product_description`**: Extended marketing copy (mean 83 words). Missing descriptions (13.97% of catalog) are handled safely without dropping records by treating them as empty strings (`""`).

### 2.2 Tokenization Strategy
To ensure strict consistency between indexing and querying without aggressive term loss:
- Both document text and search queries are tokenized using an alphanumeric regular expression:
  ```python
  re.findall(r'[a-zA-Z0-9]+(?:\.[0-9]+)?', text.lower())
  ```
- **Preserved Information:**
  - Case normalization (lowercasing).
  - Numerical specifications, fractions, and decimal measurements (e.g. `6.5`, `7`, `100`, `39.6`).
  - Single-word modifiers and prepositions (e.g. `by`, `with`, `for`, `set`) are deliberately retained rather than aggressively stripped by stopword lists, preserving brand queries like *"black 5 drawer dresser by guilford"*.
- **Corpus Statistics:**
  - Total indexed documents: 42,994
  - Average document length: 227.5 tokens
  - Tokenization latency: 18.86 seconds on CPU.

---

## 3. Retrieval Architecture (`BM25Okapi`)

We employ the classical Robertson-Spärck Jones Okapi BM25 ranking function via `rank_bm25`:

$$\text{Score}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{f(t, D) \cdot (k_1 + 1)}{f(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

- **Hyperparameters:**
  - $k_1 = 1.5$ (term frequency saturation parameter)
  - $b = 0.75$ (document length normalization penalty)
- **Index Building Latency:** 7.34 seconds.
- **Query Processing:**
  - All 480 queries from `query.csv` were processed sequentially.
  - Scores across the 42,994 catalog products were ranked via descending sort (`np.argsort`).
  - Top 10 products per query were extracted, ensuring strict deduplication and valid 1-to-10 rank assignments.
  - Query retrieval latency: 58.89 seconds across 480 queries (~122.7 ms per query on laptop CPU).
- **Saved Results:** `outputs/bm25_results.csv` contains exactly 4,800 rows (`480 * 10`) adhering to `query_id, product_id, rank, score`.

---

## 4. Evaluation Methodology & Research Safeguards

### 4.1 Relevance Mapping
WANDS relevance annotations are mapped to standard graded integer utilities:
- **Exact:** $2$ (fully satisfies user intent and all constraints)
- **Partial:** $1$ (satisfies broad intent or category, but violates one or more specific criteria)
- **Irrelevant:** $0$ (does not satisfy user intent)

### 4.2 Duplicate-Label Aggregation Policy
An audit of `label.csv` revealed 1,467 duplicate `(query_id, product_id)` pairs (3,042 total rows):
- **1,453 pairs** have identical ratings across multiple annotators (redundant judgements).
- **14 pairs** exhibit rater disagreement (8 pairs between `Exact` and `Partial`; 6 pairs between `Partial` and `Irrelevant`).
- **Defensible Aggregation Policy (`policy='max'`):**
  In accordance with standard pooled Information Retrieval benchmark methodology (TREC / Cranfield), we adopt an optimistic policy:
  $$\text{Score}(q, p) = \max_{r \in \text{ratings}(q, p)} \text{Score}(r)$$
  *Rationale:* In specialized e-commerce search, relevance can depend on subtle technical compatibility or obscure material properties that only certain annotators identify. Selecting the maximum prevents penalizing the retrieval system when at least one human judge confirmed relevance.
- **Sensitivity Analysis:**
  To guarantee research transparency, we tested a conservative `policy='min'`. The resulting difference in overall nDCG@10 was negligible ($\Delta = +0.00005$), confirming that the 14 disagreements do not confound the benchmark.

### 4.3 Handling Unjudged Products & Coverage
In real-world pooling (like WANDS), not every catalog product has been evaluated by human judges:
- **Mean Judged Coverage @ 10:** **79.02%** of top-10 products retrieved by BM25 were present in the judged pool. The remaining 20.98% are unjudged.
- **Unjudged Treatment:** Following standard Cranfield convention, unjudged items are assigned gain $0$ when computing standard rank metrics.
- *Limitation Note:* Because 20.98% of retrieved items are unjudged, standard nDCG and Precision underestimate true retrieval quality. Judged Coverage must always be reported alongside rank metrics when comparing models.

### 4.4 Zero-Exact Queries (101 queries)
- **101 out of 480 queries (21.04%)** have **zero Exact judgements** in WANDS (only Partial or Irrelevant items exist in their judged pools).
- **Impact on Metrics:**
  - For `nDCG@10`: Calculated using all available grades (Exact=2, Partial=1). Queries with only Partial items still receive legitimate positive nDCG credit.
  - For `Recall@10 (Exact)`: The denominator (total catalog Exact items) is 0 for these 101 queries. Computing recall on a zero denominator is mathematically undefined. Therefore, `Recall@10 (Exact)` is reported over the **379 queries with $\ge 1$ Exact match**.
  - For `Recall@10 (Any Relevant)`: Evaluated across the 479 queries that possess at least one Exact or Partial match.

---

## 5. Empirical Results

### Summary Table

| Metric | Score | Evaluation Scope / Interpretation |
|---|---|---|
| **nDCG@10** | **0.6457** ($\pm 0.3224$) | Graded relevance (Exact=2, Partial=1, Irrelevant=0; unjudged=0) |
| **MRR@10 (Exact)** | **0.5469** | First rank of an Exact product (strict requirement) |
| **MRR@10 (Any Relevant)** | **0.8347** | First rank of an Exact or Partial product (lenient intent) |
| **Recall@10 (Exact)** | **0.2718** | Evaluated on the 379 queries with $\ge 1$ Exact match |
| **Recall@10 (Any Relevant)** | **0.0567** | Evaluated on the 479 queries with $\ge 1$ Relevant match |
| **Judged Coverage @ 10** | **79.02%** | Proportion of retrieved top-10 products found in WANDS ground truth |

*Results archived in [`outputs/baseline_comparison.csv`](file:///c:/Users/singh/OneDrive/Desktop/NLP/SpecMatch/outputs/baseline_comparison.csv).*

### Qualitative Inspection & Error Analysis

Inspection of BM25 top-5 retrievals highlights both the strengths and weaknesses of lexical retrieval:

1. **High-Relevance Lexical Overlap (`dinosaur` -> Kids Wall Décor):**
   - Query 2: `"dinosaur"`
   - Retrieved:
     - Rank 1: Product 14418 (*"dinosaur institute diy assemble dinosaur..."*) — **Exact** (Score: 12.26)
     - Rank 2: Product 34739 (*"dinosaur whirl set"*) — **Exact** (Score: 12.02)
     - Rank 3: Product 34735 (*"dinosaur standup"*) — **Exact** (Score: 11.95)
   - *Observation:* BM25 performs well when the query is a specific entity token.

2. **Constraint Violation Failure Mode (`smart coffee table`):**
   - Query 1: `"smart coffee table"` (Class: Coffee & Cocktail Tables)
   - Retrieved:
     - Rank 1: Product 34862 (*"sobro smart end table with built-in outlets"*) — **Partial** (Score: 15.00)
     - Rank 2: Product 33698 (*"smart coffee table with storage"*) — **Exact** (Score: 13.04)
     - Rank 3: Product 1308 (*"shaker coffee table"*) — **Partial** (Score: 12.66)
   - *Observation:* Rank 1 matches "smart" and "table" but violates the category constraint ("end table" instead of "coffee table"), while Rank 3 matches "coffee table" but violates the "smart" feature constraint.
   - This empirically confirms the motivation for **SpecMatch**: BM25 scores high lexical overlap without understanding whether individual terms represent hard categorical constraints versus optional attributes.

---

## 6. Execution & Reproducibility Command

To reproduce the complete BM25 baseline from the workspace root:

```powershell
$env:PYTHONPATH="SpecMatch"; & "SpecMatch\.venv\Scripts\python.exe" "SpecMatch\experiments\01_bm25_baseline.py"
```

Execution takes approximately **91 seconds** on standard laptop CPU hardware without external dependencies or internet access.

