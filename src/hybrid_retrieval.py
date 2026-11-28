"""
hybrid_retrieval.py
-------------------
Reciprocal Rank Fusion (RRF) over BM25 and Semantic rankings.

RRF(d) = 1 / (k + rank_BM25(d)) + 1 / (k + rank_Semantic(d))
         k = 60  (standard default)

Products missing from one ranking contribute nothing from that ranking
(they are not penalized; they simply receive no score from it).
"""

import sys
import os
import time

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path regardless of CWD
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import OUTPUTS_DIR

# Convert Path objects to str for compatibility
OUTPUTS_DIR = str(OUTPUTS_DIR)


# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------
DEFAULT_K = 60
DEFAULT_TOP_K = 10
BM25_RESULTS_PATH = os.path.join(OUTPUTS_DIR, "bm25_results.csv")
SEMANTIC_RESULTS_PATH = os.path.join(OUTPUTS_DIR, "semantic_results.csv")
HYBRID_RESULTS_PATH = os.path.join(OUTPUTS_DIR, "hybrid_results.csv")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_ranked_results(path: str) -> pd.DataFrame:
    """
    Load a retrieval result CSV produced by BM25 or Semantic baselines.

    Expected columns: query_id, product_id, rank, score
    Returns DataFrame with dtypes: int64 query_id, int64 product_id,
                                    int64 rank, float64 score.
    """
    df = pd.read_csv(path)

    required = {"query_id", "product_id", "rank", "score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {missing}. Found: {list(df.columns)}")

    df["query_id"] = df["query_id"].astype(int)
    df["product_id"] = df["product_id"].astype(int)
    df["rank"] = df["rank"].astype(int)
    df["score"] = df["score"].astype(float)

    return df


def load_rrf_inputs(
    bm25_path: str = BM25_RESULTS_PATH,
    semantic_path: str = SEMANTIC_RESULTS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load both baseline result files.

    Returns
    -------
    bm25_df, semantic_df  — DataFrames grouped-ready.
    """
    print(f"Loading BM25 results from:     {bm25_path}")
    bm25_df = load_ranked_results(bm25_path)
    print(f"  -> {len(bm25_df):,} rows, {bm25_df['query_id'].nunique()} queries")

    print(f"Loading Semantic results from:  {semantic_path}")
    semantic_df = load_ranked_results(semantic_path)
    print(f"  -> {len(semantic_df):,} rows, {semantic_df['query_id'].nunique()} queries")

    # Confirm originals are intact (non-destructive sanity check only)
    _verify_unchanged(bm25_df, label="BM25")
    _verify_unchanged(semantic_df, label="Semantic")

    return bm25_df, semantic_df


def _verify_unchanged(df: pd.DataFrame, label: str) -> None:
    """Light sanity check that the loaded file looks correct (non-modifying)."""
    n_queries = df["query_id"].nunique()
    n_rows = len(df)
    if n_queries != 480:
        print(f"  [WARN] {label}: expected 480 queries, found {n_queries}")
    if n_rows != 4800:
        print(f"  [WARN] {label}: expected 4,800 rows, found {n_rows}")
    dups = df.duplicated(subset=["query_id", "product_id"]).sum()
    if dups > 0:
        print(f"  [WARN] {label}: {dups} duplicate (query_id, product_id) pairs")


# ---------------------------------------------------------------------------
# RRF fusion
# ---------------------------------------------------------------------------

def compute_rrf(
    bm25_df: pd.DataFrame,
    semantic_df: pd.DataFrame,
    k: int = DEFAULT_K,
    top_k: int = DEFAULT_TOP_K,
) -> pd.DataFrame:
    """
    Fuse BM25 and Semantic rankings using Reciprocal Rank Fusion.

    RRF(d) = 1 / (k + rank_BM25(d)) + 1 / (k + rank_Semantic(d))

    Parameters
    ----------
    bm25_df      : DataFrame with columns [query_id, product_id, rank, score]
    semantic_df  : same schema
    k            : RRF smoothing constant (default 60)
    top_k        : products to return per query (default 10)

    Returns
    -------
    DataFrame with columns [query_id, product_id, rank, score]
    sorted by (query_id asc, rank asc), 4800 rows total.
    """
    t0 = time.time()

    # Build lookup dicts: (query_id, product_id) -> rank  — O(n) each
    bm25_rank: dict[tuple[int, int], int] = {
        (int(r.query_id), int(r.product_id)): int(r.rank)
        for r in bm25_df.itertuples(index=False)
    }
    semantic_rank: dict[tuple[int, int], int] = {
        (int(r.query_id), int(r.product_id)): int(r.rank)
        for r in semantic_df.itertuples(index=False)
    }

    # Union of query IDs
    all_query_ids = sorted(
        set(bm25_df["query_id"].unique()) | set(semantic_df["query_id"].unique())
    )

    # Pre-build per-query product sets from each list
    bm25_by_query: dict[int, list[int]] = (
        bm25_df.groupby("query_id")["product_id"]
        .apply(list)
        .to_dict()
    )
    semantic_by_query: dict[int, list[int]] = (
        semantic_df.groupby("query_id")["product_id"]
        .apply(list)
        .to_dict()
    )

    records: list[dict] = []

    for qid in all_query_ids:
        # Union of candidate products for this query
        bm25_pids = set(bm25_by_query.get(qid, []))
        sem_pids = set(semantic_by_query.get(qid, []))
        all_pids = bm25_pids | sem_pids

        # Compute RRF score for each candidate
        scored: list[tuple[float, int]] = []
        for pid in all_pids:
            rrf = 0.0
            b_rank = bm25_rank.get((qid, pid))
            s_rank = semantic_rank.get((qid, pid))
            if b_rank is not None:
                rrf += 1.0 / (k + b_rank)
            if s_rank is not None:
                rrf += 1.0 / (k + s_rank)
            scored.append((rrf, pid))

        # Sort: descending score, then ascending product_id as tiebreaker
        scored.sort(key=lambda x: (-x[0], x[1]))

        # Keep top-k
        for new_rank, (rrf_score, pid) in enumerate(scored[:top_k], start=1):
            records.append(
                {
                    "query_id": qid,
                    "product_id": pid,
                    "rank": new_rank,
                    "score": round(rrf_score, 8),
                }
            )

    hybrid_df = pd.DataFrame(records, columns=["query_id", "product_id", "rank", "score"])
    elapsed = time.time() - t0
    print(f"RRF fusion complete: {len(hybrid_df):,} rows in {elapsed:.2f}s")
    return hybrid_df


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_hybrid_results(
    hybrid_df: pd.DataFrame,
    expected_queries: int = 480,
    top_k: int = DEFAULT_TOP_K,
) -> bool:
    """
    Validate hybrid retrieval results.

    Checks:
    - Correct number of queries
    - Exactly top_k products per query
    - No duplicate (query_id, product_id) pairs
    - Ranks run 1..top_k per query
    - Scores are non-negative and descending per query

    Returns True if all checks pass.
    """
    ok = True

    n_queries = hybrid_df["query_id"].nunique()
    if n_queries != expected_queries:
        print(f"  [FAIL] Expected {expected_queries} queries; found {n_queries}")
        ok = False
    else:
        print(f"  [OK]  {n_queries} unique query IDs")

    per_query = hybrid_df.groupby("query_id").size()
    wrong = per_query[per_query != top_k]
    if len(wrong) > 0:
        print(f"  [FAIL] {len(wrong)} queries do not have exactly {top_k} results")
        ok = False
    else:
        print(f"  [OK]  All queries have exactly {top_k} results")

    dups = hybrid_df.duplicated(subset=["query_id", "product_id"]).sum()
    if dups > 0:
        print(f"  [FAIL] {dups} duplicate (query_id, product_id) pairs")
        ok = False
    else:
        print(f"  [OK]  No duplicate (query_id, product_id) pairs")

    total = len(hybrid_df)
    expected_rows = expected_queries * top_k
    if total != expected_rows:
        print(f"  [FAIL] Expected {expected_rows} rows; found {total}")
        ok = False
    else:
        print(f"  [OK]  Total row count: {total}")

    # Check ranks per query
    rank_ok = True
    for qid, grp in hybrid_df.groupby("query_id"):
        expected_ranks = set(range(1, top_k + 1))
        actual_ranks = set(grp["rank"].tolist())
        if actual_ranks != expected_ranks:
            rank_ok = False
            break
    if not rank_ok:
        print(f"  [FAIL] Some queries have incorrect rank sequences")
        ok = False
    else:
        print(f"  [OK]  Rank sequences 1..{top_k} correct for all queries")

    # Scores descending per query
    score_ok = True
    for qid, grp in hybrid_df.groupby("query_id"):
        grp_sorted = grp.sort_values("rank")
        scores = grp_sorted["score"].tolist()
        if scores != sorted(scores, reverse=True):
            score_ok = False
            break
    if not score_ok:
        print(f"  [FAIL] Scores are not descending by rank in all queries")
        ok = False
    else:
        print(f"  [OK]  Scores are descending by rank")

    return ok


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_hybrid_results(
    hybrid_df: pd.DataFrame,
    path: str = HYBRID_RESULTS_PATH,
) -> None:
    """Save hybrid results to CSV."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    hybrid_df.to_csv(path, index=False)
    print(f"Saved hybrid results -> {path}  ({len(hybrid_df):,} rows)")
