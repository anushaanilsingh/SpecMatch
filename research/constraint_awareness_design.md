# Constraint Awareness Design: Extraction, Matching, and Reranking

**SpecMatch: Constraint-Aware Semantic Retrieval for E-Commerce Product Search**  
MSc NLP Research & Engineering Specification — Task 5  
*Document Version: 1.0 | Date: November 4, 2026*

---

## Executive Summary

Standard dense semantic retrieval models (such as `all-MiniLM-L6-v2`) exhibit severe **constraint blindness**: they map domain-specific lexical constraints (e.g., color `navy`, material `cast iron`, dimension `18x18`, brand `Moen`) into broad category vector neighbourhoods. While this succeeds at topical alignment (retrieving pillows for a pillow query), it frequently retrieves items violating explicit user constraints (retrieving pink or yellow pillows when the user explicitly demanded `navy`).

This specification presents a rigorous design for **Constraint-Aware Semantic Retrieval** on the WANDS e-commerce benchmark without altering pre-computed candidate pools or fine-tuning models. It outlines:
1. An empirical audit of WANDS product metadata.
2. An analysis of constrained queries within the 480 WANDS queries.
3. A standardized JSON-compatible constraint extraction schema.
4. An attribute normalization and multi-field matching engine operating under three-state logic (`SATISFIED`, `VIOLATED`, `UNKNOWN`).
5. A configurable, soft-penalty reranking formulation that preserves original retrieval scores while penalizing constraint violations.
6. A dual-track evaluation framework decoupling relevance metrics (nDCG@10, MRR@10) from constraint satisfaction rates.

---

## 1. Product Metadata Audit

WANDS contains 42,994 product records across 9 columns. Below is the audited distribution and reliability of each field for constraint extraction.

| Field | Non-Null Count | Coverage (%) | Primary Utility & Format | Reliability for Constraints |
|---|---|---|---|---|
| `product_id` | 42,994 | 100.0% | Unique integer identifier | Perfect (Primary Key) |
| `product_name` | 42,994 | 100.0% | Free text; includes brand, model, color, dimensions | Very High (unstructured, noisy) |
| `product_class` | 40,142 | 93.4% | Standardized category leaf node (e.g. `Area Rugs`) | High for category constraints |
| `category hierarchy`| 41,438 | 96.4% | Forward-slash path (e.g. `Furniture / Living / Chairs`)| High for hierarchical constraints |
| `product_description`| 36,986 | 86.0% | Unstructured narrative text | Medium (verbose, marketing noise) |
| `product_features` | 42,994 | 100.0% | Delimited key-value string: `key:val\|key:val` | **Highest (semi-structured)** |
| `rating_count` | 33,542 | 78.0% | Aggregate review count | Low (not a constraint attribute) |
| `average_rating` | 33,542 | 78.0% | Average star rating [1.0 - 5.0] | Low (quality signal, not constraint) |
| `review_count` | 33,542 | 78.0% | Review count | Low |

### 1.1 In-Depth Analysis of `product_features`

The `product_features` string is the richest structured metadata field in WANDS. It parses into key-value pairs delimited by `|` with internal `:` separation. However, empirical inspection reveals key inconsistencies:

1. **Attribute Naming Fragmentation:**
   - **Color:** Found primarily under `color` (15,214 products, 35.4%), but also under `finish`, `basecolor`, `brightcolor`, `countertopfinish`, `metalfinishapplication`.
   - **Material:** Spread across `primarymaterial` (10,376 products, 24.1%), `framematerial` (9,519 products, 22.1%), `material` (8,253 products, 19.2%), `topmaterial` (2,741 products), `upholsterymaterial` (1,844 products).
   - **Dimensions:** Highly standardized keys: `overallwidth-sidetoside` (73.0%), `overallheight-toptobottom` (73.6%), `overalldepth-fronttoback` (64.5%).
   - **Brand:** The explicit key `brand` is present in **exactly 1 product record out of 42,994** in `product_features`. Brand names are overwhelmingly embedded inside `product_name` (e.g., *"Guilford 5 Drawer Dresser"*, *"Moen Arbor Faucet"*) or in keys like `manufacturerproductname`.
   - **Count / Component:** Expressed as `numberofdrawers`, `numberoflights`, `numberofpieces`.

2. **Formatting and Value Formatting Variations:**
   - Whitespace anomalies: `primarymaterial : stainless steel`, `color :  espresso  `.
   - Compound values: `solid + manufactured wood`, `microfiber / polyester`, `black / bronze`.
   - Units in dimensions: `64.7`, `14.2 ''`, `1.375 ''`, `500 lbs`.

3. **Inconsistency & Information Asymmetry:**
   - A product may have `color: black` in `product_features`, but its title reads *"Guilford Dark Charcoal Chest"*.
   - Approximately **64.6%** of products do not have an explicit `color` key in `product_features`, yet their color is explicitly stated in `product_name` or `product_description`.
   - **Design Rule:** A constraint matching engine must search hierarchical fallback layers:
     $$\text{Field Priority: } \text{Structured Features} \rightarrow \text{Product Name} \rightarrow \text{Product Description}$$

---

## 2. Constrained Query Analysis

Of the 480 queries in WANDS, systematic linguistic auditing classifies **107 to 124 queries (~22.3% to 25.8%)** as containing explicit product constraints.

### 2.1 Taxonomy of Query Constraints

We identify five primary constraint types in user queries:

```
                               ┌──────── Query Constraints ────────┐
                               │                                   │
                    ┌──────────┴──────────┐             ┌──────────┴──────────┐
                Categorical            Categorical          Scalar / Range       Entity / Spec
                (Color)                (Material)        (Size / Count / Dim)       (Brand)
```

1. **Color Constraints (54 queries):**
   - Explicit single color: `turquoise pillows` (Q003), `dark gray dresser` (Q032), `burnt orange curtains` (Q031).
   - Compound / modifier colors: `light and navy blue decorative pillow` (Q022), `matte black hooks` (Q049), `clear` (Q006).
   - Slang / abbreviations: `blk 18x18 seat cushions` (Q016).

2. **Material Constraints (42 queries):**
   - Pure materials: `acrylic clear chair` (Q006), `leather chairs` (Q026), `porcelain loaf pan` (Q047).
   - Surface / Wood types: `driftwood mirror` (Q007), `white and wood` (Q023), `wood coffee table` (Q024).

3. **Size / Dimension / Count Constraints (50 queries):**
   - Standardized sizing: `king poster bed` (Q010), `twin xl mattress topper` (Q148).
   - Exact dimensions: `blk 18x18 seat cushions` (Q016), `3 1/2 inch drawer pull` (Q030), `bar stool 24 inches height` (Q037).
   - Numerical count / component: `5 drawer dresser` (Q015), `4 light vanity light` (Q018).
   - Relative size modifiers: `large spoon and fork wall decor` (Q012).

4. **Brand Constraints (14 queries):**
   - Pattern `"by <brand>"`: `black 5 drawer dresser by guilford` (Q015), `johan desk by laurel foundry` (Q280), `area rug by allmodern` (Q300).
   - Direct leading brand token: `moen matte black hooks` (Q049), `kohler whitehaven sink` (Q094), `delta trinsic` (Q111).

5. **Multi-Constraint Queries (Compound Constraints):**
   - Q015: `"black 5 drawer dresser by guilford"` $\rightarrow$ `Color: black`, `Count: 5 drawer`, `Brand: guilford`, `Category: dresser`.
   - Q016: `"blk 18x18 seat cushions"` $\rightarrow$ `Color: black`, `Dimension: 18x18`, `Category: seat cushions`.
   - Q018: `"chrome bathroom 4 light vanity light"` $\rightarrow$ `Color/Finish: chrome`, `Count: 4 light`, `Category: vanity light`.

### 2.2 Ambiguous Cases & Non-Constraint Descriptors

Not all adjectives are constraints. We establish strict boundaries:
- **Style / Aesthetic Descriptors:** `"modern"`, `"rustic"`, `"boho"`, `"smart"` (e.g., Q001 `smart coffee table`), `"driftwood"` (can be style or material). These reflect intent/theme better handled by semantic embedding, not hard attribute constraints.
- **Subject / Semantic Concepts:** `"dinosaur"` (Q002), `"home sweet home sign"` (Q008). These are target topics, not attribute filters.
- **Functional Requirements:** `"beds that have leds"` (Q014), `"sofa with ottoman"` (Q005), `"closet storage with zipper"` (Q017). These represent structural features, best handled via feature existence checks rather than scalar matching.

---

## 3. Constraint Extraction Schema

To represent extracted constraints deterministically, we specify a formal schema.

### 3.1 JSON / Pydantic Schema Specification

Each query can contain zero, one, or multiple constraints:

```json
{
  "query_id": 15,
  "raw_query": "black 5 drawer dresser by guilford",
  "has_constraints": true,
  "constraints": [
    {
      "constraint_id": "c_15_0",
      "attribute": "color",
      "original_phrase": "black",
      "normalized_value": "black",
      "operator": "EQUALS",
      "extraction_method": "regex_lexicon",
      "confidence": 1.0
    },
    {
      "constraint_id": "c_15_1",
      "attribute": "drawer_count",
      "original_phrase": "5 drawer",
      "normalized_value": 5,
      "operator": "EQUALS",
      "extraction_method": "pattern_numeric",
      "confidence": 0.95
    },
    {
      "constraint_id": "c_15_2",
      "attribute": "brand",
      "original_phrase": "guilford",
      "normalized_value": "guilford",
      "operator": "EQUALS",
      "extraction_method": "rule_by_prefix",
      "confidence": 0.90
    }
  ]
}
```

### 3.2 Supported Attributes and Operators

| Attribute | Extracted Canonical Types | Supported Operators | Example Queries |
|---|---|---|---|
| `color` | String (canonical color token) | `EQUALS`, `IN` | Q003 (`turquoise`), Q016 (`blk` $\rightarrow$ `black`) |
| `material` | String (canonical material token)| `EQUALS`, `CONTAINS` | Q006 (`acrylic`), Q026 (`leather`) |
| `size_category`| String (`king`, `queen`, `twin`, `xl`)| `EQUALS` | Q010 (`king poster bed`) |
| `dimension` | Numeric / Structured pair (`(W, H)`) | `APPROX_EQUALS` ($\pm 10\%$) | Q016 (`18x18`), Q037 (`24 inches height`) |
| `count` | Integer scalar | `EQUALS`, `GREATER_EQUAL` | Q015 (`5 drawer`), Q018 (`4 light`) |
| `brand` | String (lowercase brand name) | `EQUALS`, `CONTAINS` | Q015 (`guilford`), Q049 (`moen`) |

---

## 4. Attribute Normalization Strategy

Raw text in both queries and product catalogs must be mapped to canonical vocabularies before comparison.

### 4.1 Color Normalization Dictionary

```python
COLOR_SYNONYM_MAP = {
    # Slang and Abbreviations
    "blk": "black",
    "wht": "white",
    "gry": "gray",
    "grey": "gray",
    
    # Specific Tones mapped to Base + Extended Canonical
    "espresso": "espresso",       # also subsumes brown
    "navy": "navy",               # also subsumes blue
    "charcoal": "charcoal",       # also subsumes dark gray / black
    "ivory": "ivory",             # also subsumes off-white / beige
    "cream": "cream",
    "gold": "gold",
    "rose gold": "rose gold",
    "chrome": "chrome",           # metal color/finish
    "silver": "silver",
    "bronze": "bronze",
    "brass": "brass",
    "turquoise": "turquoise",     # also matches teal
    "teal": "teal"
}
```

### 4.2 Material Normalization Dictionary

```python
MATERIAL_SYNONYM_MAP = {
    "wooden": "wood",
    "solid wood": "wood",
    "hardwood": "wood",
    "metallic": "metal",
    "steel": "steel",
    "stainless steel": "stainless steel",
    "acrylic": "acrylic",
    "lucite": "acrylic",
    "plexiglass": "acrylic",
    "pleather": "faux leather",
    "leatherette": "faux leather",
    "genuine leather": "leather"
}
```

### 4.3 Dimension Normalization

- Regex parser converts fractional and inch variants:
  - `"3 1/2 inch"` $\rightarrow$ `3.5`
  - `"18x18"` $\rightarrow$ `width: 18.0, depth: 18.0`
  - `"24 inches"` $\rightarrow$ `24.0`

---

## 5. Product-Constraint Matching Logic

A fundamental flaw of naive constraint filtering is treating missing product metadata as a constraint violation. In e-commerce catalogs, vendor-supplied attribute tables are incomplete (e.g., 64.6% of WANDS products lack a dedicated `color` key in `product_features`).

We enforce a **Three-State Matching Model**:

$$\text{State}(P, c) \in \{\text{SATISFIED}, \text{VIOLATED}, \text{UNKNOWN}\}$$

```
                               ┌──────────────────────────┐
                               │ Extracted Constraint (c) │
                               └────────────┬─────────────┘
                                            │
                             Has Product Metadata for Attribute?
                                            │
                      ┌─────────────────────┴─────────────────────┐
                     YES                                         NO
                      │                                           │
         Matches Query Constraint?                      Search Unstructured Fields
                      │                                (Product Name / Description)
            ┌─────────┴─────────┐                                 │
           YES                  NO                       ┌────────┴────────┐
            │                    │                     FOUND            NOT FOUND
      ┌───────────┐        ┌──────────┐                  │                  │
      │ SATISFIED │        │ VIOLATED │             ┌───────────┐      ┌─────────┐
      └───────────┘        └──────────┘             │ SATISFIED │      │ UNKNOWN │
                                                    └───────────┘      └─────────┘
```

### 5.1 Formal Matching Rules per State

1. **`SATISFIED`:**
   - Case A (Direct Structured Match): The target field (e.g. `product_features['color']`) exists and equals or subsumes the normalized constraint value (e.g. Query `black`, Product `color: black` or `color: matte black`).
   - Case B (Direct Textual Match): If the structured key is absent, the exact normalized constraint phrase appears unambiguously in `product_name` (e.g., Product title contains *"18 x 18 Pillow"*).

2. **`VIOLATED`:**
   - The structured attribute key exists, has a known non-empty value, but explicitly **conflicts** with the constraint.
   - *Example:* Query requires `color: navy`. Product has `product_features['color']: yellow`. This is a definitive **`VIOLATED`**.
   - *Example:* Query requires `size: king`. Product has `product_features['headboardtype']: twin`. This is a definitive **`VIOLATED`**.

3. **`UNKNOWN`:**
   - The product metadata does not mention the attribute in `product_features`, nor is the attribute mentioned in `product_name` or `product_description`.
   - *Crucial Safeguard:* `UNKNOWN` **must not** be penalized as `VIOLATED`. An unknown attribute means the catalog was unannotated, not that the product fails the constraint.

### 5.2 Attribute Resolution Mapping

| Constraint Type | Primary Structured Keys Checked | Secondary Text Fallback Checked | Violation Condition |
|---|---|---|---|
| `color` | `color`, `finish`, `basecolor`, `primarycolor` | `product_name` regex boundary | Structured color exists AND has no token overlap with query color |
| `material` | `primarymaterial`, `framematerial`, `material` | `product_name`, `product_description` | Structured material exists AND conflicts with query material |
| `dimension` | `overallwidth-sidetoside`, `overallheight-toptobottom` | `product_name` dimensions | Structured dimension exists AND $|d_{prod} - d_{req}| > 0.15 \times d_{req}$ |
| `count` | `numberofdrawers`, `numberoflights` | `product_name` | Key exists AND $val_{prod} \neq val_{req}$ |
| `brand` | `brand`, `manufacturerproductname` | `product_name` token prefix | Product name contains a recognized competing brand name |

---

## 6. Proposed Constraint-Aware Reranking Formulation

### 6.1 Why Soft Reranking Over Hard Filtering?

1. **Preserving Recall:** In catalog retrieval, hard-filtering candidates with `VIOLATED` or `UNKNOWN` can catastrophically empty the candidate pool (e.g. if only 2 of the top 10 products have structured color metadata, hard filtering leaves an incomplete result set).
2. **Catalog Noise:** Annotator errors or partial compatibility (e.g., multi-colored rugs matching a "blue" query) would be discarded by hard binary filters.
3. **Smooth Controllability:** A soft penalty parameter allows tuning the trade-off between semantic topicality and strict constraint satisfaction.

### 6.2 Mathematical Formulation

Let $d \in \mathcal{C}_q$ be a candidate product retrieved in the baseline top-$K$ list for query $q$.  
Let $S_{\text{base}}(q, d)$ be the normalized baseline retrieval score, and let $R(q, d) \in \{1, 2, \dots, K\}$ be its rank in the baseline list.

For a query $q$ with a set of extracted constraints $\mathcal{K}_q = \{c_1, c_2, \dots, c_m\}$ ($m \ge 1$):

For each constraint $c \in \mathcal{K}_q$ and product $d$, define the constraint status score $s(c, d)$:

$$s(c, d) = \begin{cases} 
+1.0 & \text{if } \text{State}(d, c) = \text{SATISFIED} \\
0.0 & \text{if } \text{State}(d, c) = \text{UNKNOWN} \\
-1.0 & \text{if } \text{State}(d, c) = \text{VIOLATED}
\end{cases}$$

We compute the aggregate Constraint Satisfaction Score $\Delta_{\text{constraint}}(q, d)$:

$$\Delta_{\text{constraint}}(q, d) = \frac{1}{|\mathcal{K}_q|} \sum_{c \in \mathcal{K}_q} \Big( w_{\text{sat}} \cdot \mathbb{I}[s(c, d) = +1] - w_{\text{pen}} \cdot \mathbb{I}[s(c, d) = -1] \Big)$$

Where:
- $w_{\text{sat}} \ge 0$: Reward weight for explicitly satisfying a constraint (default: $0.10$).
- $w_{\text{pen}} \ge 0$: Penalty weight for explicitly violating a constraint (default: $0.35$).
- $\mathbb{I}[\cdot]$: Indicator function.
- When $\text{State}(d, c) = \text{UNKNOWN}$, no reward and no penalty are applied ($0.0$).

### 6.3 Final Reranking Score

#### Formulation A: Direct Score Interpolation (for BM25 or Normalized Dense Scores)
$$S_{\text{rerank}}(q, d) = S_{\text{norm}}(q, d) \cdot \Big( 1 + \Delta_{\text{constraint}}(q, d) \Big)$$

#### Formulation B: Rank-Based Multiplier (for Hybrid RRF Results)
Since RRF produces reciprocal rank scores where absolute values are small ($\approx 0.015 - 0.033$), we apply a multiplicative constraint modifier:

$$S_{\text{rerank\_RRF}}(q, d) = S_{\text{RRF}}(q, d) \times \exp\Big( \lambda \cdot \Delta_{\text{constraint}}(q, d) \Big)$$

Where:
- $\lambda \in [0.5, 2.0]$ controls the reranking aggressiveness.
- If all constraints are **`SATISFIED`**, $S_{\text{rerank}} = S_{\text{RRF}} \times e^{+\lambda w_{\text{sat}}}$ (boosts candidate up the ranks).
- If a constraint is **`VIOLATED`**, $S_{\text{rerank}} = S_{\text{RRF}} \times e^{-\lambda w_{\text{pen}}}$ (demotes candidate down the ranks).
- If all constraints are **`UNKNOWN`**, $S_{\text{rerank}} = S_{\text{RRF}} \times e^0 = S_{\text{RRF}}$ (original rank is preserved).

Ties are broken deterministically using the original retrieval rank $R_{\text{base}}(q, d)$, then `product_id`.

---

## 7. Dual-Track Evaluation Methodology

Crucially, **WANDS relevance labels (`Exact`, `Partial`, `Irrelevant`) cannot be used as constraint annotations**. WANDS annotators judged overall topical relevance according to general search guidelines, and annotators occasionally rated products with wrong colors as "Partial" or even "Exact" if the product type was an ideal match.

Therefore, we evaluate the constraint-aware retrieval system along two independent dimensions:

```
                      ┌──────────────── Dual-Track Evaluation ────────────────┐
                      │                                                       │
         ┌────────────┴────────────┐                             ┌────────────┴────────────┐
             Track A: Relevance                                      Track B: Constraints
      (Standard IR Benchmark Quality)                          (Constraint Satisfaction Rate)
         • nDCG@10                                               • Satisfaction Rate @ 10
         • MRR@10 (Exact & Any)                                  • Violation Rate @ 10
         • Recall@10 (Exact)                                     • Unknown Metadata Rate @ 10
         • Judged Coverage @ 10                                  • Per-attribute Breakdown
```

### 7.1 Track A: Retrieval Relevance Metrics (Standard Benchmark)
Calculated identically to Tasks 2, 3, and 4 to verify whether reranking improves or harms core IR quality:
- **nDCG@10** (policy=`max`)
- **MRR@10 (Exact)**
- **MRR@10 (Any Relevant)**
- **Recall@10 (Exact)** (on qualifying queries)
- **Judged Coverage@10**

### 7.2 Track B: Constraint Satisfaction Metrics (Constraint Precision)
Calculated exclusively over the subset of **constrained queries** ($N \approx 107 - 124$):

1. **Constraint Satisfaction Rate @ 10 (CSR@10):**
   $$\text{CSR@10} = \frac{1}{|\mathcal{Q}_{\text{constr}}|} \sum_{q \in \mathcal{Q}_{\text{constr}}} \frac{\sum_{d \in \text{Top10}(q)} \mathbb{I}[\text{All Constraints Satisfied}]}{10}$$

2. **Constraint Violation Rate @ 10 (CVR@10):**
   $$\text{CVR@10} = \frac{1}{|\mathcal{Q}_{\text{constr}}|} \sum_{q \in \mathcal{Q}_{\text{constr}}} \frac{\sum_{d \in \text{Top10}(q)} \mathbb{I}[\ge 1 \text{ Constraint Violated}]}{10}$$

3. **Unknown Metadata Rate @ 10 (UMR@10):**
   $$\text{UMR@10} = \frac{1}{|\mathcal{Q}_{\text{constr}}|} \sum_{q \in \mathcal{Q}_{\text{constr}}} \frac{\sum_{d \in \text{Top10}(q)} \mathbb{I}[\text{No Violation, but } \ge 1 \text{ Unknown}]}{10}$$

4. **Per-Attribute Compliance (Color, Material, Dimension, Brand):**
   - Compliance rate computed separately for color-constrained queries vs. material-constrained queries.

---

## 8. Risks and Limitations

1. **Candidate Pool Truncation:** Reranking cannot surface products that were missing from the initial top-10 retrieval pool. If the baseline retriever failed to retrieve any black dressers, reranking cannot conjure them.
   - *Mitigation:* In subsequent phases, expand candidate retrieval depth from top-10 to top-50 or top-100 before reranking back to top-10.
2. **Metadata Sparsity:** High rate of missing structured fields (64.6% missing `color` key) means many products default to `UNKNOWN`.
   - *Mitigation:* Multi-stage fallback parsing: search `product_features` first, then title regex, then description tokens.
3. **Color Polysemy & Compound Terms:** Terms like `"rose gold"`, `"matte black"`, `"driftwood"` risk being split into distinct words (e.g., treating `"driftwood mirror"` as material `wood` + color `driftwood`).
   - *Mitigation:* Longest-match-first matching dictionary.
4. **WANDS Relevance Pool Bias:** If reranking demotes an unconstrained "Exact" match in favor of a constrained "Unjudged" match, official nDCG@10 will artificially decrease due to unjudged items being scored as 0.
   - *Mitigation:* Dual reporting of nDCG alongside CSR@10.

---

## 9. Recommended Implementation Sequence

To maintain strict scientific rigor and avoid breaking existing baselines, the implementation should proceed in four modular steps:

```
Step 1: Constraint Extractor Module (src/constraint_extractor.py)
   └── Unit-tested regex & rule parser; outputs validated JSON constraints for all 480 queries.

Step 2: Product Attribute Matcher (src/constraint_matcher.py)
   └── Multi-field parser returning SATISFIED, VIOLATED, UNKNOWN for any (product, constraint) pair.

Step 3: Constraint-Aware Reranker (src/constraint_reranker.py)
   └── Applies soft penalty formulation B to BM25, Semantic, and Hybrid rankings.

Step 4: Dual Evaluation Experiment (experiments/04_constraint_reranking.py)
   └── Evaluates Track A (nDCG, MRR) and Track B (CSR, CVR, UMR); outputs comparative tables and reports.
```

---

*End of Design Specification. Awaiting user review before implementation.*

