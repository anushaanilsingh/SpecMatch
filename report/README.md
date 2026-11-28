# SpecMatch IEEE Research Paper

This directory contains the complete IEEE-formatted research paper for the MSc project:  
**SpecMatch: Constraint-Aware Semantic Reranking for E-Commerce Product Retrieval**.

---

## 📄 File Inventory

1. **`SpecMatch_IEEE_Paper.tex`**: The primary LaTeX document formatted strictly in official IEEE conference two-column layout (`\documentclass[conference]{IEEEtran}`).
2. **`figures/`**: Directory containing all 5 high-resolution figures referenced in the paper:
   - `01_label_distribution.png`: WANDS human relevance judgement distribution ($N=233,448$).
   - `02_missing_metadata.png`: Missing metadata percentages across the 42,994 products.
   - `03_baseline_retrieval_comparison.png`: Performance across BM25, Semantic, and Hybrid baselines.
   - `04_constraint_satisfaction_violation_rank1.png`: Dual-chart showing CSR@1 increase and CVR@1 drop.
   - `05_relevance_preservation_ndcg.png`: Track A nDCG@10 preservation before vs. after reranking.

---

## 🛠️ Compilation Instructions

Because this execution environment is configured as a lightweight CPU-first machine without a pre-installed native TeX distribution (e.g., MiKTeX or TeX Live), the PDF can be compiled using either **Overleaf** or any standard LaTeX distribution.

### Option A: Compile via Overleaf (Recommended)
1. Navigate to [Overleaf](https://www.overleaf.com).
2. Create a **New Project** $\rightarrow$ **Upload Project**.
3. Zip this `report/` folder (containing `SpecMatch_IEEE_Paper.tex` and the `figures/` subfolder) and upload it.
4. Set compiler to **pdfLaTeX** and click **Recompile**. Overleaf automatically includes `IEEEtran.cls` and standard math/graphics packages.

### Option B: Local Compilation via Command Line
If compiling on a machine with TeX Live or MiKTeX installed:

```bash
cd report
pdflatex SpecMatch_IEEE_Paper.tex
pdflatex SpecMatch_IEEE_Paper.tex
```
*(Running `pdflatex` twice resolves cross-references, citation numbers, and table alignments).*

---

## 📑 Paper Structure Overview

The paper spans an estimated 7--8 two-column IEEE formatted pages across the following sections:
- **Title and Author Placeholders**
- **Abstract & Index Terms**: High-level problem statement, methodology, WANDS benchmark, and headline findings.
- **Section I. Introduction**: Motivation, failure modes of lexical and dense retrieval, research question, and contributions.
- **Section II. Related Work**: Literature review spanning BM25, Sentence-BERT, Reciprocal Rank Fusion, faceted e-commerce search, and attribute extraction.
- **Section III. Dataset and Exploratory Data Analysis**: Deep audit of WANDS (42,994 products, 480 queries, 233,448 labels), duplicate handling (`policy='max'`), and attribute sparsity.
- **Section IV. Proposed Methodology**: Full technical details of product document construction, three retrieval baselines, rule-based constraint extractor, three-state matcher (\texttt{SATISFIED}, \texttt{VIOLATED}, \texttt{UNKNOWN}), and soft exponential reranker:
  $$\Delta(q, d) = \frac{0.10 N_{\text{SAT}} - 0.35 N_{\text{VIOLATED}}}{|\mathcal{K}_q|}, \quad S_{\text{rerank}} = S_{\text{base}} \times e^{\lambda \Delta}$$
- **Section V. Experimental Setup**: Dual-track evaluation metrics: Track A (nDCG@10, MRR@10, Coverage) and Track B (CSR@1, CVR@1, MRR_Constraint).
- **Section VI. Results and Discussion**: Quantitative benchmark tables comparing baselines vs. reranked models, showing a 33.6 percentage point drop in Rank-1 violations for BM25 and 26.1 percentage point drop for Semantic search.
- **Section VII. Statistical Analysis and Audit**: Paired two-tailed $t$-tests and Wilcoxon signed-rank tests confirming relevance invariance ($p > 0.37$) and marginal hybrid significance ($p = 0.0340$), alongside failure case studies exposing WANDS pooling bias.
- **Section VIII. Limitations**: Candid examination of top-10 candidate pool truncation, catalog sparsity, and offline evaluation constraints.
- **Section IX. Conclusion and Future Work**: Summary answering the central research question and outlining future research directions.
- **References**: 13 real, fully verified academic citations formatted in IEEE style.

