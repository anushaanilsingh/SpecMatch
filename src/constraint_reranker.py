"""
constraint_reranker.py
----------------------
Constraint-aware reranker for SpecMatch.

Applies soft exponential reranking to candidate retrieval results:
    S_rerank(q, d) = S_base(q, d) * exp(lambda * Delta_constraint(q, d))

Where:
    Delta_constraint(q, d) = 1/|K_q| * sum_c (w_sat * I[SATISFIED] - w_pen * I[VIOLATED])
    w_sat = 0.10 (reward for explicit constraint satisfaction)
    w_pen = 0.35 (penalty for explicit constraint violation)
    I[UNKNOWN] = 0 (neutral, no penalty/reward for missing metadata)
    lambda = 1.0 (default aggressiveness)

Preserves baseline candidates and does not discard products through hard filtering.
"""

import sys
import os
import math
import json
import pandas as pd
from typing import Dict, Any, List, Optional

# Ensure project root is on sys.path
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import OUTPUTS_DIR
from src.constraint_matcher import ConstraintMatcher


def rerank_candidates(
    candidates_df: pd.DataFrame,
    products_df: pd.DataFrame,
    constraints_data: Dict[str, Any],
    lambda_param: float = 1.0,
    top_k: int = 10
) -> pd.DataFrame:
    """
    Apply constraint-aware soft exponential reranking to a candidate DataFrame.

    Parameters:
    -----------
    candidates_df: pd.DataFrame with [query_id, product_id, rank, score]
    products_df: pd.DataFrame indexed by product_id with [product_name, product_features, product_description]
    constraints_data: dict loaded from extracted_constraints.json
    lambda_param: float aggressiveness parameter (default: 1.0)
    top_k: int number of products to return per query (default: 10)

    Returns:
    --------
    pd.DataFrame with [query_id, product_id, rank, score, original_rank, original_score, delta_constraint, constraint_statuses]
    """
    # Ensure indexed lookup for products
    if products_df.index.name != "product_id":
        prod_lookup = products_df.set_index("product_id")
    else:
        prod_lookup = products_df

    queries_dict = constraints_data.get("queries", {})
    reranked_records = []

    for qid, group in candidates_df.groupby("query_id"):
        qid_str = str(qid)
        q_info = queries_dict.get(qid_str, {})
        constraints = q_info.get("constraints", [])

        scored_candidates = []

        for _, row in group.iterrows():
            pid = int(row["product_id"])
            orig_rank = int(row["rank"])
            orig_score = float(row["score"])

            if pid in prod_lookup.index:
                prod_row = prod_lookup.loc[pid]
                eval_res = ConstraintMatcher.evaluate_all(constraints, prod_row)
                delta = eval_res["score_delta"]
                statuses = eval_res["statuses"]
            else:
                # If product missing from metadata table, neutral
                delta = 0.0
                statuses = ["UNKNOWN"] * len(constraints)

            # Soft exponential modifier
            multiplier = math.exp(lambda_param * delta)
            new_score = orig_score * multiplier

            scored_candidates.append({
                "query_id": qid,
                "product_id": pid,
                "original_rank": orig_rank,
                "original_score": orig_score,
                "delta_constraint": delta,
                "constraint_statuses": statuses,
                "score": new_score
            })

        # Sort descending by new_score; tie-break deterministically by original_rank then product_id
        scored_candidates.sort(key=lambda x: (-x["score"], x["original_rank"], x["product_id"]))

        # Assign new ranks up to top_k
        for new_rank, item in enumerate(scored_candidates[:top_k], start=1):
            reranked_records.append({
                "query_id": item["query_id"],
                "product_id": item["product_id"],
                "rank": new_rank,
                "score": round(item["score"], 8),
                "original_rank": item["original_rank"],
                "original_score": round(item["original_score"], 8),
                "delta_constraint": round(item["delta_constraint"], 4),
                "constraint_statuses": str(item["constraint_statuses"])
            })

    reranked_df = pd.DataFrame(reranked_records)
    return reranked_df
