# SpecMatch: WANDS Dataset Exploratory Analysis & Feasibility Study

**Project:** SpecMatch: Constraint-Aware Semantic Retrieval for E-Commerce Product Search  
**Dataset:** Wayfair ANNotation Dataset (WANDS)  
**Date:** November 2026  
**Status:** Completed Initial Exploratory Analysis  

---

## 1. Executive Summary & Research Suitability

The objective of **SpecMatch** is to investigate whether semantic product retrieval can improve search relevance while preserving explicit user constraints (colour, material, size, brand, and compatibility).

To determine whether the official WANDS dataset is structurally viable for constraint-aware retrieval, we performed an exhaustive empirical examination of `product.csv`, `query.csv`, and `label.csv`.

**Core Finding:**
The WANDS dataset is **exceptionally well-suited** for constraint-aware semantic retrieval. While general product descriptions and categories suffer from missing values (up to 13.97%), the `product_features` field has **100% fill rate (0 missing values)** and contains rich, semi-structured key-value attribute pairs (spanning 7,962 distinct feature keys) covering colours, materials, dimensions, weights, styles, and brands. Furthermore, over **22.3% of queries contain explicit lexical constraint terms** (colour, material, dimension, or size modifiers), providing an ideal testbed for evaluating standard semantic search failures (e.g., retrieving a brown wooden chair when the query demands an "acrylic clear chair" or a "black 5 drawer dresser").

---

## 2. Dataset Inventory & Structural Verification

| File Name | File Size | Row Count | Column Count | Primary Key / Index | Missing Values Present? |
|---|---|---|---|---|---|
| `product.csv` | 90,664,126 bytes (~86.5 MB) | 42,994 | 9 | `product_id` | Yes (in 6 of 9 columns) |
| `query.csv` | 20,423 bytes (~20.0 KB) | 480 | 3 | `query_id` | Yes (in 1 column: `query_class`, 6 nulls) |
| `label.csv` | 5,969,683 bytes (~5.7 MB) | 233,448 | 4 | `id` | No (0 nulls across all columns) |

*Note: All raw files are tab-delimited (`\t`) despite having the `.csv` file extension.*

---

## 3. Schema & Data Integrity Analysis

### 3.1 `product.csv`
- **Total Records:** 42,994
- **Unique Product IDs:** 42,994 (0 duplicates; perfectly unique)

| Column Name | Stored Dtype | Logical Type | Null Count | Null % | Description / Semantic Content |
|---|---|---|---|---|---|
| `product_id` | `int64` | Identifier | 0 | 0.00% | Unique integer identifier for each product |
| `product_name` | `object` | Unstructured Text | 0 | 0.00% | Concatenated title/name (mean length: 6.75 words, range: 1–49) |
| `product_class` | `object` | Categorical | 2,852 | 6.63% | Fine-grained taxonomy node (e.g. `Beds`, `Slow Cookers`) |
| `category hierarchy` | `object` | Hierarchical Text | 1,556 | 3.62% | Slash-delimited path (e.g. `Furniture / Bedroom Furniture / Beds`) |
| `product_description` | `object` | Free Text | 6,008 | 13.97% | Marketing description (mean: 83.02 words, max: 791 words) |
| `product_features` | `object` | Semi-Structured KV | 0 | 0.00% | Pipe-delimited key-value specifications (`key : value`) |
| `rating_count` | `float64` | Numeric | 9,452 | 21.98% | Number of customer ratings received |
| `average_rating` | `float64` | Numeric | 9,452 | 21.98% | Mean star rating (1.0 to 5.0 scale) |
| `review_count` | `float64` | Numeric | 9,452 | 21.98% | Number of written customer reviews |

### 3.2 `query.csv`
- **Total Records:** 480
- **Unique Query IDs:** 480 (0 duplicates; perfectly unique)

| Column Name | Stored Dtype | Logical Type | Null Count | Null % | Description / Semantic Content |
|---|---|---|---|---|---|
| `query_id` | `int64` | Identifier | 0 | 0.00% | Unique integer identifier for each query |
| `query` | `object` | Text | 0 | 0.00% | Lowercase user search query string |
| `query_class` | `object` | Categorical | 6 | 1.25% | Target product class mapped to query (188 distinct classes) |

- **Query Statistics:**
  - Word length: min = 1, max = 10, mean = 3.38 words, median = 3.0 words.
  - Character length: min = 3, max = 67, mean = 20.98 characters, median = 20.0 characters.
  - Top query classes: `Wall Art` (20), `Accent Chairs` (16), `Area Rugs` (15), `Beds` (15), `Coffee & Cocktail Tables` (10), `Dressers & Chests` (10), `Desks` (9).

### 3.3 `label.csv`
- **Total Records:** 233,448
- **Unique Label IDs (`id`):** 233,448 (0 duplicates)
- **Missing Values:** 0 across all columns

| Column Name | Stored Dtype | Logical Type | Null Count | Null % | Description |
|---|---|---|---|---|---|
| `id` | `int64` | Identifier | 0 | 0.00% | Row identifier |
| `query_id` | `int64` | Foreign Key | 0 | 0.00% | References `query.csv` |
| `product_id` | `int64` | Foreign Key | 0 | 0.00% | References `product.csv` |
| `label` | `object` | Ordinal Label | 0 | 0.00% | Relevance judgement (`Exact`, `Partial`, `Irrelevant`) |

- **Relevance Label Distribution:**
  - **Partial:** 146,633 records (62.81%) — The product matches the broad intent or category but violates one or more specific criteria or desired attributes.
  - **Irrelevant:** 61,201 records (26.22%) — The product is completely outside the user's intent.
  - **Exact:** 25,614 records (10.97%) — The product satisfies all aspects of the search query.

---

## 4. Referential Integrity & Relational Verification

1. **Query Coverage:**
   - All 480 queries from `query.csv` appear in `label.csv` (100% query coverage).
   - Label count per query: min = 1, max = 4,329, mean = 486.4, median = 216.5 judgements per query.
   - **Crucial Finding:** 101 queries have **0 Exact matches** in the ground truth (only Partial and/or Irrelevant labels). When evaluating retrieval pipelines with metrics such as MRR or Recall@k on Exact items, these 101 queries must either be evaluated with graded relevance (NDCG) or isolated in an ablation study.

2. **Product Coverage:**
   - 42,986 out of 42,994 products from `product.csv` are referenced in `label.csv`.
   - Exactly 8 products in `product.csv` were never judged in `label.csv` (`product_id`s: unjudged catalog products).
   - Referential integrity: 0 invalid foreign keys (no product or query in `label.csv` is absent from the parent tables).

3. **Multi-Annotator Duplicate Pairs:**
   - There are **1,575 duplicate `(query_id, product_id)` pairs** (involving 3,042 rows).
   - **1,453 pairs** possess identical labels (redundant duplicate ratings from multiple annotators).
   - **14 pairs** exhibit rater disagreement (e.g. `query_id` 0, `product_id` 31306 has both `Irrelevant` and `Partial`).
   - *Protocol Decision:* In compliance with research safeguards, raw rows are preserved without modification. When building evaluation ground truths, we will document an explicit tie-breaking policy (e.g., majority voting or pessimistic/optimistic mapping) without silent dropping.

---

## 5. Constraint Attribute Analysis (Colour, Material, Size, Brand)

### 5.1 Product Feature Richness
The `product_features` column contains pipe-separated key-value pairs (`key : value` or `key:value`). Analysis reveals:
- **Total distinct keys:** 7,962 unique feature keys across the catalog.
- **Colour attributes:**
  - Primary key `color` appears in 26,295 products (61.2% of the catalog).
  - Specialized colour keys (`basecolor`, `upholsterycolor`, `topcolor`, `finish`) cover an additional 15,000+ products.
  - In total, over 75,000 colour attribute instances are explicitly recorded.
- **Material attributes:**
  - `primarymaterial`: 10,860 products (25.3%).
  - `framematerial`: 10,396 products (24.2%).
  - `material`: 9,010 products (21.0%).
  - `upholsterymaterial`: 7,247 products (16.9%).
  - `basematerial`: 6,832 products (15.9%).
  - Detailed material types (`woodspecies`, `fabric`, `hardwarematerial`) appear extensively.
- **Size and Dimension attributes:**
  - `overallwidth-sidetoside`: 46,687 instances.
  - `overallheight-toptobottom`: 37,136 instances.
  - `overalldepth-fronttoback`: 29,674 instances.
  - `weightcapacity`: 15,125 instances.
  - `mattresssize`: 4,756 instances (`twin`, `queen`, `king`, `full`).
- **Brand attributes:**
  - Brands are represented in `category hierarchy` (e.g. `Browse By Brand / All-Clad`), within `product_name` prefixes, and inside feature keys (`supplierintendedandapproveduse`, `manufacturer`).

### 5.2 Query Constraints Presence
A preliminary lexical scan across the 480 queries reveals that users frequently specify explicit hard constraints:
- **Colour Constraints:** 45 queries (9.4%) explicitly specify a color modifier (e.g., `turquoise pillows`, `burnt orange curtains`, `black 5 drawer dresser by guilford`, `light and navy blue decorative pillow`).
- **Material Constraints:** 35 queries (7.3%) specify a material constraint (e.g., `acrylic clear chair`, `leather chairs`, `jordanna solid wood rocking`, `wood coffee table set by storage`).
- **Size / Dimension Constraints:** 37 queries (7.7%) specify dimensions, sizing, or capacities (e.g., `king poster bed`, `tall storage cabinet`, `king size bed`, `large spoon and fork wall decor`).
- **Composite Constraints:** Over **22.3% (107 queries)** combine at least one explicit attribute constraint with an item category.

---

## 6. Research Safeguards & Design Decisions

1. **No Silent Row Drops:** No missing values in `product.csv` will be deleted; missing descriptions are filled with an empty string or combined with `product_name` and `product_features`.
2. **Unjudged Pairs:** In WANDS, unjudged query-product pairs must **never** be treated as false negatives or irrelevant during pool evaluation; evaluations must adhere to the WANDS evaluation protocol (evaluating ranked lists over judged pools or utilizing standard Bpref/NDCG).
3. **Annotation Separation:** WANDS relevance labels (`Exact`, `Partial`, `Irrelevant`) are independent of constraint extraction ground truth. In future phases, constraint annotations will be maintained in `data/annotations/` without contaminating `data/raw/label.csv`.
4. **Reproducible Baseline:** The initial BM25 baseline should index `product_name` + `product_features` + `product_description` on CPU using `rank-bm25`.

---

## 7. Conclusion

The WANDS dataset provides an ideal empirical foundation for the SpecMatch project. The high prevalence of structured feature metadata juxtaposed with exact constraint queries directly mirrors the core failure mode of modern dense vector retrieval in e-commerce: dense embeddings easily match semantic similarity (e.g. matching any bed or chair) while failing hard Boolean constraints (e.g. king vs twin, wood vs metal, black vs white).

