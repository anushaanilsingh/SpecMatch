"""
SpecMatch Semantic Retrieval Module.
Implements dense bi-encoder semantic search over the WANDS product catalog using
sentence-transformers/all-MiniLM-L6-v2 on CPU.
Supports disk caching of normalized product embeddings, fast cosine similarity,
and deduplicated top-k retrieval.
"""

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

# Ensure project root is in sys.path
_current_file = Path(__file__).resolve()
_project_root = _current_file.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.config import OUTPUTS_DIR, DEFAULT_DEVICE
from src.preprocessing import build_product_document

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


def load_semantic_model(
    model_name: str = DEFAULT_MODEL_NAME, 
    device: str = DEFAULT_DEVICE
) -> SentenceTransformer:
    """
    Load SentenceTransformer model on the specified device (CPU by default).
    Enforces evaluation mode and disables gradients.
    """
    print(f"Loading SentenceTransformer model '{model_name}' on device '{device}'...")
    t0 = time.perf_counter()
    model = SentenceTransformer(model_name, device=device)
    model.eval()
    elapsed = time.perf_counter() - t0
    print(f"Model loaded in {elapsed:.2f}s (Max Sequence Length: {model.max_seq_length}, Dim: {model.get_sentence_embedding_dimension()}).")
    return model


def get_or_create_product_embeddings(
    products_df: pd.DataFrame,
    model: SentenceTransformer,
    batch_size: int = 128,
    force_recompute: bool = False,
    output_dir: Optional[Path] = None
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Retrieve cached product embeddings or compute them using the SentenceTransformer model.
    Embeddings are L2-normalized to enable fast dot-product cosine similarity.
    
    Files:
      - outputs/product_embeddings.npy: shape (42994, 384), float32
      - outputs/product_embedding_ids.npy: shape (42994,), int64
      
    Returns:
        embeddings: np.ndarray of shape (N, 384)
        product_ids: np.ndarray of shape (N,)
        time_taken_seconds: float (0.0 if loaded from cache)
    """
    out_dir = output_dir or OUTPUTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    
    emb_path = out_dir / "product_embeddings.npy"
    id_path = out_dir / "product_embedding_ids.npy"
    
    expected_pids = products_df['product_id'].values.astype(np.int64)
    expected_count = len(products_df)
    
    # 1. Check cache validity
    if not force_recompute and emb_path.exists() and id_path.exists():
        print(f"Found existing product embedding cache at: {emb_path.name} & {id_path.name}")
        t0 = time.perf_counter()
        cached_pids = np.load(id_path)
        cached_embs = np.load(emb_path)
        
        # Verify shape and alignment
        if (
            len(cached_pids) == expected_count 
            and cached_embs.shape == (expected_count, EMBEDDING_DIM)
            and np.array_equal(cached_pids, expected_pids)
        ):
            t_load = time.perf_counter() - t0
            print(f"Successfully loaded cached embeddings: shape={cached_embs.shape}, dtype={cached_embs.dtype} in {t_load:.3f}s.")
            return cached_embs, cached_pids, 0.0
        else:
            print("Cache mismatch detected (shape or product IDs mismatch). Recomputing embeddings...")

    # 2. Extract product text using identical preprocessing as BM25
    print(f"Constructing text for all {expected_count:,} products using build_product_document...")
    t_text = time.perf_counter()
    # Fast iteration using DataFrame records
    product_texts = [build_product_document(row) for _, row in products_df.iterrows()]
    print(f"Constructed {len(product_texts):,} product texts in {time.perf_counter() - t_text:.2f}s.")
    
    # 3. Batch encode product texts
    print(f"Encoding {expected_count:,} product texts (batch_size={batch_size}, CPU)...")
    t_enc = time.perf_counter()
    with torch.no_grad():
        embeddings = model.encode(
            product_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,  # Crucial for dot-product = cosine similarity
            convert_to_numpy=True
        )
    enc_time = time.perf_counter() - t_enc
    embeddings = embeddings.astype(np.float32)
    
    print(f"Encoded {expected_count:,} products in {enc_time:.2f}s ({expected_count / enc_time:.1f} products/sec).")
    
    # 4. Save embeddings and IDs
    np.save(emb_path, embeddings)
    np.save(id_path, expected_pids)
    print(f"Saved product embeddings ({embeddings.nbytes / (1024*1024):.2f} MB) to: {emb_path}")
    print(f"Saved product IDs ({expected_pids.nbytes / 1024:.2f} KB) to: {id_path}")
    
    return embeddings, expected_pids, enc_time


def encode_queries(
    queries_df: pd.DataFrame,
    model: SentenceTransformer,
    batch_size: int = 64
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Encode all user search queries using SentenceTransformer.
    Normalizes embeddings for cosine similarity.
    """
    query_texts = queries_df['query'].astype(str).tolist()
    query_ids = queries_df['query_id'].values.astype(np.int64)
    
    print(f"Encoding {len(query_texts)} queries (batch_size={batch_size})...")
    t0 = time.perf_counter()
    with torch.no_grad():
        q_embeddings = model.encode(
            query_texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True
        )
    q_time = time.perf_counter() - t0
    q_embeddings = q_embeddings.astype(np.float32)
    print(f"Encoded {len(query_texts)} queries in {q_time:.3f}s ({q_time / len(query_texts) * 1000:.2f} ms/query).")
    return q_embeddings, query_ids, q_time


def semantic_retrieve(
    query_embeddings: np.ndarray,
    query_ids: np.ndarray,
    product_embeddings: np.ndarray,
    product_ids: np.ndarray,
    top_k: int = 10
) -> Tuple[pd.DataFrame, float]:
    """
    Execute dense vector retrieval via dot product (cosine similarity).
    Retrieves top_k products per query.
    
    Returns:
        results_df: DataFrame with columns ['query_id', 'product_id', 'rank', 'score']
        retrieval_latency: Elapsed time in seconds
    """
    print(f"Computing cosine similarity matrix: ({query_embeddings.shape[0]} queries x {product_embeddings.shape[0]} products)...")
    t0 = time.perf_counter()
    
    # Dot product of L2-normalized embeddings equals cosine similarity: range [-1.0, 1.0]
    similarity_matrix = query_embeddings @ product_embeddings.T  # shape (num_queries, num_products)
    
    records = []
    num_queries = len(query_ids)
    
    for i in range(num_queries):
        qid = int(query_ids[i])
        scores_row = similarity_matrix[i]
        
        # Argsort gives descending ranks
        top_indices = np.argsort(scores_row)[::-1][:top_k]
        
        for rank_idx, prod_idx in enumerate(top_indices, start=1):
            pid = int(product_ids[prod_idx])
            score = float(scores_row[prod_idx])
            records.append({
                'query_id': qid,
                'product_id': pid,
                'rank': rank_idx,
                'score': score
            })
            
    retrieval_latency = time.perf_counter() - t0
    results_df = pd.DataFrame(records)
    print(f"Semantic retrieval completed in {retrieval_latency:.3f}s ({retrieval_latency / num_queries * 1000:.2f} ms/query).")
    return results_df, retrieval_latency


def save_semantic_results(
    results_df: pd.DataFrame, 
    output_path: Optional[Path] = None
) -> Path:
    """
    Save semantic retrieval results to CSV adhering to the schema:
    query_id, product_id, rank, score
    """
    dest = output_path or (OUTPUTS_DIR / "semantic_results.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    
    required_cols = ['query_id', 'product_id', 'rank', 'score']
    results_df[required_cols].to_csv(dest, index=False)
    print(f"Saved {len(results_df):,} semantic retrieval rows to: {dest}")
    return dest


def validate_semantic_results(results_df: pd.DataFrame, total_queries: int, top_k: int = 10):
    """
    Verify ranking constraints: deduplication, rank order, score monotonicity.
    """
    expected_rows = total_queries * top_k
    if len(results_df) != expected_rows:
        raise AssertionError(f"Expected {expected_rows} rows, got {len(results_df)}")
        
    dups = results_df.duplicated(subset=['query_id', 'product_id']).sum()
    if dups > 0:
        raise AssertionError(f"Found {dups} duplicate (query_id, product_id) in semantic rankings!")
        
    for qid, group in results_df.groupby('query_id'):
        ranks = group['rank'].tolist()
        if ranks != list(range(1, top_k + 1)):
            raise AssertionError(f"Invalid rank sequence for query {qid}: {ranks}")
        scores = group['score'].tolist()
        for i in range(len(scores) - 1):
            if scores[i] < scores[i+1]:
                raise AssertionError(f"Scores not descending for query {qid}: {scores}")
                
    print(f"Validation PASSED: {len(results_df):,} semantic rankings verified.")


if __name__ == "__main__":
    from src.data_loader import load_products, load_queries
    
    print("Testing semantic retrieval module on subset...")
    prods = load_products().head(20)
    queries = load_queries().head(3)
    
    model = load_semantic_model()
    p_embs, p_pids, _ = get_or_create_product_embeddings(prods, model, batch_size=10, force_recompute=True, output_dir=OUTPUTS_DIR / "test")
    q_embs, q_ids, _ = encode_queries(queries, model)
    res_df, _ = semantic_retrieve(q_embs, q_ids, p_embs, p_pids, top_k=5)
    validate_semantic_results(res_df, total_queries=3, top_k=5)
    print(res_df.head(6))

