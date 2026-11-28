"""
SpecMatch BM25 Retrieval Module.
Implements Okapi BM25 retrieval over the WANDS product catalog using rank-bm25.
Retrieves top-k products per query, preserves product IDs, scores, and ranks,
and guarantees deduplicated rankings.
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

# Ensure project root is in sys.path
_current_file = Path(__file__).resolve()
_project_root = _current_file.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.config import OUTPUTS_DIR
from src.preprocessing import prepare_corpus, prepare_query


class BM25Retriever:
    """
    BM25Okapi Retriever optimized for CPU execution on e-commerce catalog search.
    """
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.bm25: Optional[BM25Okapi] = None
        self.corpus_product_ids: List[int] = []
        self.is_indexed: bool = False
        
    def fit(self, tokenized_corpus: List[List[str]], corpus_product_ids: List[int]) -> "BM25Retriever":
        """
        Build the BM25 index over the pre-tokenized corpus.
        """
        if len(tokenized_corpus) != len(corpus_product_ids):
            raise ValueError("Corpus length does not match product IDs length.")
            
        print(f"Building BM25 index over {len(tokenized_corpus):,} documents (k1={self.k1}, b={self.b})...")
        t0 = time.perf_counter()
        self.bm25 = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)
        self.corpus_product_ids = corpus_product_ids
        self.is_indexed = True
        elapsed = time.perf_counter() - t0
        print(f"BM25 index built in {elapsed:.3f} seconds.")
        return self

    def retrieve_single(self, query_tokens: List[str], top_k: int = 10) -> List[Tuple[int, int, float]]:
        """
        Retrieve top-k ranked products for a single tokenized query.
        
        Returns:
            List of (rank, product_id, score) tuples, where rank starts at 1.
        """
        if not self.is_indexed or self.bm25 is None:
            raise RuntimeError("BM25Retriever must be fit before retrieval.")
            
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top indices sorted in descending order of score
        # Using argsort gives deterministic, fully sorted indices
        sorted_indices = np.argsort(scores)[::-1]
        
        results: List[Tuple[int, int, float]] = []
        seen_products = set()
        
        rank = 1
        for idx in sorted_indices:
            pid = self.corpus_product_ids[idx]
            if pid in seen_products:
                continue
            seen_products.add(pid)
            score = float(scores[idx])
            results.append((rank, pid, score))
            rank += 1
            if rank > top_k:
                break
                
        return results

    def retrieve_all(
        self, 
        queries_df: pd.DataFrame, 
        top_k: int = 10
    ) -> pd.DataFrame:
        """
        Run retrieval across all queries and return a standardized results DataFrame.
        """
        records = []
        t0 = time.perf_counter()
        
        for _, q_row in queries_df.iterrows():
            qid = int(q_row['query_id'])
            q_text = str(q_row['query'])
            q_tokens = prepare_query(q_text)
            
            ranked_items = self.retrieve_single(q_tokens, top_k=top_k)
            for rank, pid, score in ranked_items:
                records.append({
                    'query_id': qid,
                    'product_id': pid,
                    'rank': rank,
                    'score': score
                })
                
        elapsed = time.perf_counter() - t0
        results_df = pd.DataFrame(records)
        print(f"Retrieved top-{top_k} products for {len(queries_df)} queries in {elapsed:.3f} seconds ({elapsed/len(queries_df)*1000:.2f} ms/query).")
        return results_df


def save_retrieval_results(results_df: pd.DataFrame, output_path: Optional[Path] = None) -> Path:
    """
    Save retrieval results to CSV adhering to the required schema:
    query_id, product_id, rank, score
    """
    dest = output_path or (OUTPUTS_DIR / "bm25_results.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    
    # Verify columns and ordering
    required_cols = ['query_id', 'product_id', 'rank', 'score']
    if not all(col in results_df.columns for col in required_cols):
        raise ValueError(f"Results DataFrame must contain columns: {required_cols}")
        
    results_df[required_cols].to_csv(dest, index=False)
    print(f"Saved {len(results_df):,} retrieval rows to: {dest}")
    return dest


def validate_results_dataframe(results_df: pd.DataFrame, total_queries: int, top_k: int = 10):
    """
    Sanity-check retrieval results for correctness, deduplication, and ordering.
    """
    # 1. Total rows check
    expected_rows = total_queries * top_k
    if len(results_df) != expected_rows:
        raise AssertionError(f"Expected {expected_rows} rows, got {len(results_df)}")
        
    # 2. Check each query has exactly top_k results
    counts = results_df.groupby('query_id').size()
    if (counts != top_k).any():
        bad_q = counts[counts != top_k].index.tolist()
        raise AssertionError(f"Queries with count != {top_k}: {bad_q}")
        
    # 3. Check for duplicates within queries
    dups = results_df.duplicated(subset=['query_id', 'product_id']).sum()
    if dups > 0:
        raise AssertionError(f"Found {dups} duplicate (query_id, product_id) in rankings!")
        
    # 4. Check ranks are 1..top_k and scores are descending
    for qid, group in results_df.groupby('query_id'):
        ranks = group['rank'].tolist()
        if ranks != list(range(1, top_k + 1)):
            raise AssertionError(f"Invalid rank sequence for query {qid}: {ranks}")
        scores = group['score'].tolist()
        # Verify non-increasing (descending or equal)
        for i in range(len(scores) - 1):
            if scores[i] < scores[i+1]:
                raise AssertionError(f"Scores not descending for query {qid}: {scores}")
                
    print(f"Validation PASSED: {len(results_df):,} rankings verified (no dups, correct ranks 1..{top_k}, descending scores).")


if __name__ == "__main__":
    from src.data_loader import load_products, load_queries
    
    print("Testing BM25Retriever on small subset...")
    prods = load_products().head(50)
    corpus, pids, _ = prepare_corpus(prods)
    
    retriever = BM25Retriever()
    retriever.fit(corpus, pids)
    
    queries = load_queries().head(5)
    res = retriever.retrieve_all(queries, top_k=5)
    validate_results_dataframe(res, total_queries=5, top_k=5)
    print("\nSample top-5 results:")
    print(res.head(10))

