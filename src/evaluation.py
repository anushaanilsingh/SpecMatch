"""
SpecMatch Evaluation Module.
Implements standardized Information Retrieval evaluation metrics for e-commerce search.
Supports nDCG@K, MRR@K, Recall@K, and Judged Coverage@K.
Provides robust duplicate label aggregation and handles unjudged pool boundaries transparently.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd

# Ensure project root is in sys.path
_current_file = Path(__file__).resolve()
_project_root = _current_file.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.config import LABEL_FILE

# Canonical WANDS relevance scale
RELEVANCE_MAP: Dict[str, int] = {
    'Exact': 2,
    'Partial': 1,
    'Irrelevant': 0
}


def aggregate_labels(
    labels_df: pd.DataFrame, 
    policy: str = 'max'
) -> Tuple[Dict[Tuple[int, int], int], Dict[str, Any]]:
    """
    Aggregate duplicate (query_id, product_id) relevance judgements in WANDS.
    
    In WANDS label.csv, 1,467 pairs have multiple ratings:
      - 1,453 pairs have unanimous labels across annotators.
      - 14 pairs have annotator disagreements (8 Exact vs Partial; 6 Partial vs Irrelevant).
      
    Aggregation Policies:
      - 'max' (default / optimistic): Standard in pooled benchmark evaluations (e.g. TREC).
        Takes the highest observed relevance (Exact > Partial > Irrelevant), ensuring
        retrievers are not penalized if at least one expert human annotator verified relevance.
      - 'min' (conservative): Takes lowest observed relevance. Requires unanimous agreement.
      - 'mode' (majority vote): Takes most frequent label; breaks ties with higher score.
      
    Returns:
        pair_to_label: Dictionary mapping (query_id, product_id) -> integer score (2, 1, or 0).
        stats: Diagnostic summary of duplicate pairs and disagreements.
    """
    dup_mask = labels_df.duplicated(subset=['query_id', 'product_id'], keep=False)
    dup_rows = labels_df[dup_mask]
    
    unique_dup_pairs = dup_rows[['query_id', 'product_id']].drop_duplicates().shape[0]
    grouped = dup_rows.groupby(['query_id', 'product_id'])['label'].unique()
    disagreements = grouped[grouped.apply(len) > 1]
    
    # Map raw string labels to integer scores
    mapped_scores = labels_df['label'].map(RELEVANCE_MAP)
    temp_df = labels_df[['query_id', 'product_id']].copy()
    temp_df['score'] = mapped_scores
    
    if policy == 'max':
        aggregated = temp_df.groupby(['query_id', 'product_id'])['score'].max()
    elif policy == 'min':
        aggregated = temp_df.groupby(['query_id', 'product_id'])['score'].min()
    elif policy == 'mode':
        def _mode_tiebreak(series):
            modes = series.mode()
            return modes.max()  # Break tie optimistically
        aggregated = temp_df.groupby(['query_id', 'product_id'])['score'].agg(_mode_tiebreak)
    else:
        raise ValueError(f"Unknown aggregation policy: {policy}. Choose 'max', 'min', or 'mode'.")
        
    pair_to_score = aggregated.to_dict()
    
    stats = {
        'total_label_rows': len(labels_df),
        'unique_pairs': len(pair_to_score),
        'duplicate_rows': int(dup_mask.sum()),
        'unique_duplicate_pairs': unique_dup_pairs,
        'disagreement_pairs_count': len(disagreements),
        'aggregation_policy': policy
    }
    
    return pair_to_score, stats


def compute_dcg_at_k(gains: List[int], k: int = 10) -> float:
    """
    Calculate Discounted Cumulative Gain at rank k with standard exponential gain:
    DCG@k = sum_{i=1}^k (2^{r_i} - 1) / log2(i + 1)
    """
    gains_k = gains[:k]
    if not gains_k:
        return 0.0
    discounts = np.log2(np.arange(len(gains_k)) + 2)
    return float(np.sum((2 ** np.array(gains_k) - 1) / discounts))


def evaluate_retrieval(
    results_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    top_k: int = 10,
    policy: str = 'max'
) -> Dict[str, Any]:
    """
    Comprehensive Information Retrieval evaluation over top-k retrieved results.
    
    Computes:
      - nDCG@10: Multi-graded relevance (Exact=2, Partial=1, Irrelevant=0).
      - MRR@10 (Exact): Mean Reciprocal Rank targeting Exact matches only.
      - MRR@10 (Any Relevant): Mean Reciprocal Rank targeting Exact or Partial matches.
      - Recall@10 (Exact): Proportion of catalog Exact matches found (over queries with Exact items).
      - Recall@10 (Any Relevant): Proportion of catalog Exact+Partial matches found.
      - Judged Coverage@10: Percentage of top-k retrieved products evaluated in the WANDS pool.
      - Zero-Exact Query Analysis: Explicit count of queries lacking Exact ground-truth items.
    """
    pair_to_score, agg_stats = aggregate_labels(labels_df, policy=policy)
    
    # Pre-organize ground truth by query for rapid lookup
    query_ground_truth: Dict[int, Dict[int, int]] = {}
    for (qid, pid), score in pair_to_score.items():
        if qid not in query_ground_truth:
            query_ground_truth[qid] = {}
        query_ground_truth[qid][pid] = score
        
    # Track metrics per query
    ndcg_list: List[float] = []
    mrr_exact_list: List[float] = []
    mrr_any_list: List[float] = []
    recall_exact_list: List[float] = []
    recall_any_list: List[float] = []
    judged_coverage_list: List[float] = []
    
    # Also track queries with zero exact items
    queries_with_zero_exact = 0
    queries_with_zero_relevant = 0
    
    # Group results by query_id
    grouped_results = results_df.groupby('query_id')
    
    for qid, q_group in grouped_results:
        q_gt = query_ground_truth.get(qid, {})
        ranked_pids = q_group.sort_values('rank')['product_id'].tolist()[:top_k]
        
        # 1. Judged coverage: which retrieved products are actually in WANDS pool?
        judged_flags = [1 if pid in q_gt else 0 for pid in ranked_pids]
        coverage = sum(judged_flags) / len(ranked_pids) if ranked_pids else 0.0
        judged_coverage_list.append(coverage)
        
        # 2. Observed gains for retrieved products (unjudged treated as 0 in standard metric)
        retrieved_gains = [q_gt.get(pid, 0) for pid in ranked_pids]
        dcg = compute_dcg_at_k(retrieved_gains, k=top_k)
        
        # 3. Ideal gains from ground truth pool (sorted descending)
        all_pool_scores = list(q_gt.values())
        ideal_gains = sorted(all_pool_scores, reverse=True)[:top_k]
        idcg = compute_dcg_at_k(ideal_gains, k=top_k)
        
        ndcg = (dcg / idcg) if idcg > 0 else 0.0
        ndcg_list.append(ndcg)
        
        # 4. MRR: First rank of relevant item
        # Exact only (score == 2)
        exact_rank = 0
        for r_idx, g in enumerate(retrieved_gains, start=1):
            if g == 2:
                exact_rank = r_idx
                break
        mrr_exact_list.append(1.0 / exact_rank if exact_rank > 0 else 0.0)
        
        # Any relevant (score >= 1)
        any_rank = 0
        for r_idx, g in enumerate(retrieved_gains, start=1):
            if g >= 1:
                any_rank = r_idx
                break
        mrr_any_list.append(1.0 / any_rank if any_rank > 0 else 0.0)
        
        # 5. Recall@k
        total_exact_in_pool = sum(1 for s in all_pool_scores if s == 2)
        total_any_in_pool = sum(1 for s in all_pool_scores if s >= 1)
        
        retrieved_exact_count = sum(1 for g in retrieved_gains if g == 2)
        retrieved_any_count = sum(1 for g in retrieved_gains if g >= 1)
        
        if total_exact_in_pool > 0:
            recall_exact_list.append(retrieved_exact_count / total_exact_in_pool)
        else:
            queries_with_zero_exact += 1
            # Note: Do not append 0.0 for undefined queries, track separately
            
        if total_any_in_pool > 0:
            recall_any_list.append(retrieved_any_count / total_any_in_pool)
        else:
            queries_with_zero_relevant += 1
            
    num_queries = len(grouped_results)
    
    summary = {
        'num_queries_evaluated': num_queries,
        'aggregation_policy': policy,
        'ndcg@10_mean': float(np.mean(ndcg_list)),
        'ndcg@10_std': float(np.std(ndcg_list)),
        'mrr@10_exact': float(np.mean(mrr_exact_list)),
        'mrr@10_any_relevant': float(np.mean(mrr_any_list)),
        'recall@10_exact': float(np.mean(recall_exact_list)) if recall_exact_list else 0.0,
        'recall@10_exact_num_valid_queries': len(recall_exact_list),
        'recall@10_any_relevant': float(np.mean(recall_any_list)) if recall_any_list else 0.0,
        'recall@10_any_num_valid_queries': len(recall_any_list),
        'judged_coverage@10_mean': float(np.mean(judged_coverage_list)),
        'queries_with_zero_exact': queries_with_zero_exact,
        'queries_with_zero_exact_pct': (queries_with_zero_exact / num_queries * 100) if num_queries > 0 else 0.0,
        'queries_with_zero_relevant': queries_with_zero_relevant,
        'aggregation_stats': agg_stats
    }
    
    return summary


if __name__ == "__main__":
    from src.data_loader import load_labels
    labels = load_labels()
    pair_map, stats = aggregate_labels(labels, policy='max')
    print("Label Aggregation Test:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

