"""
SpecMatch Preprocessing Module.
Prepares consistent, searchable text representations for products and queries.
Preserves attribute names, values, dimensions, and maintains strict index-to-product_id mappings.
"""

import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd

# Ensure project root is in sys.path
_current_file = Path(__file__).resolve()
_project_root = _current_file.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


def clean_features(features_str: Any) -> str:
    """
    Parse pipe-delimited feature strings into searchable natural text.
    Preserves attribute keys, values, and measurements without aggressive stripping.
    
    Example:
        'color : caramel|woodspecies : acacia|overallwidth-sidetoside:64.7'
        -> 'color caramel woodspecies acacia overallwidth sidetoside 64.7'
    """
    if pd.isna(features_str) or not features_str:
        return ""
        
    parts = str(features_str).split('|')
    cleaned_tokens = []
    
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if ':' in part:
            k, v = part.split(':', 1)
            k = k.strip().replace('-', ' ')
            v = v.strip().replace('-', ' ')
            cleaned_tokens.append(f"{k} {v}")
        else:
            cleaned_tokens.append(part.replace('-', ' '))
            
    return " ".join(cleaned_tokens)


def build_product_document(row: pd.Series) -> str:
    """
    Construct a unified searchable text representation for a single product record.
    Incorporates:
      1. product_name
      2. category hierarchy (or product_class fallback)
      3. product_features (parsed attribute key-values)
      4. product_description (if available)
    """
    doc_components = []
    
    # 1. Product Name (critical high-salience text)
    name = row.get('product_name')
    if pd.notna(name) and str(name).strip():
        doc_components.append(str(name).strip())
        
    # 2. Category Hierarchy / Taxonomy
    cat_hier = row.get('category hierarchy')
    if pd.notna(cat_hier) and str(cat_hier).strip():
        # Replace hierarchy separator '/' with space
        cleaned_cat = str(cat_hier).replace('/', ' ').replace('&', ' ')
        doc_components.append(cleaned_cat)
    else:
        prod_class = row.get('product_class')
        if pd.notna(prod_class) and str(prod_class).strip():
            doc_components.append(str(prod_class).strip())
            
    # 3. Product Features (rich attributes: colour, material, dimensions, brand)
    features = row.get('product_features')
    if pd.notna(features):
        cleaned_feat = clean_features(features)
        if cleaned_feat:
            doc_components.append(cleaned_feat)
            
    # 4. Product Description (free-text marketing copy)
    desc = row.get('product_description')
    if pd.notna(desc) and str(desc).strip():
        doc_components.append(str(desc).strip())
        
    return " ".join(doc_components)


def tokenize(text: str) -> List[str]:
    """
    Tokenize text into lowercase alphanumeric tokens.
    Preserves numerical specifications (e.g. '6.5', '7', '100') and terms.
    Ensures exact consistency between indexing and querying.
    """
    if not text or pd.isna(text):
        return []
    # Match words, alphanumeric identifiers, and decimal numbers
    return re.findall(r'[a-zA-Z0-9]+(?:\.[0-9]+)?', str(text).lower())


def prepare_corpus(
    products_df: pd.DataFrame
) -> Tuple[List[List[str]], List[int], Dict[int, int]]:
    """
    Build tokenized corpus for BM25 and maintain bijective index-to-product_id mappings.
    
    Returns:
        tokenized_corpus: List of token lists, one per product.
        corpus_product_ids: Ordered list of product_ids where index i corresponds to product_ids[i].
        product_id_to_idx: Inverted map from product_id -> corpus index i.
    """
    tokenized_corpus: List[List[str]] = []
    corpus_product_ids: List[int] = []
    product_id_to_idx: Dict[int, int] = {}
    
    for idx, (_, row) in enumerate(products_df.iterrows()):
        pid = int(row['product_id'])
        doc_text = build_product_document(row)
        tokens = tokenize(doc_text)
        
        tokenized_corpus.append(tokens)
        corpus_product_ids.append(pid)
        product_id_to_idx[pid] = idx
        
    return tokenized_corpus, corpus_product_ids, product_id_to_idx


def prepare_query(query_text: str) -> List[str]:
    """
    Tokenize search query using the identical tokenization logic as documents.
    """
    return tokenize(query_text)


if __name__ == "__main__":
    from src.data_loader import load_products, load_queries
    
    print("Testing preprocessing pipeline...")
    prods = load_products().head(5)
    corpus, pids, pid_map = prepare_corpus(prods)
    
    print(f"Processed sample corpus size: {len(corpus)}")
    for i in range(min(3, len(corpus))):
        print(f"  Product ID {pids[i]}: {len(corpus[i])} tokens | Preview: {corpus[i][:12]}")
        
    queries = load_queries().head(3)
    for _, q_row in queries.iterrows():
        q_tokens = prepare_query(q_row['query'])
        print(f"  Query '{q_row['query']}': {q_tokens}")

