"""
SpecMatch Data Loader Module.
Provides robust, reproducible loading of WANDS product, query, and label datasets.
Enforces tab-delimited parsing, foreign-key integrity validation, and safe null handling.
"""

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

# Ensure project root is in sys.path
_current_file = Path(__file__).resolve()
_project_root = _current_file.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.config import PRODUCT_FILE, QUERY_FILE, LABEL_FILE
import pandas as pd


def load_products(path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load WANDS product.csv.
    
    Args:
        path: Optional override path. Defaults to config.PRODUCT_FILE.
        
    Returns:
        pd.DataFrame containing product records with verified product_id.
    """
    file_path = path or PRODUCT_FILE
    if not file_path.exists():
        raise FileNotFoundError(f"Product file not found at: {file_path}")
        
    df = pd.read_csv(file_path, sep='\t', dtype={'product_id': int})
    
    # Assert integrity
    if 'product_id' not in df.columns:
        raise ValueError("Missing 'product_id' column in product.csv")
    if df['product_id'].duplicated().any():
        raise ValueError("Duplicate product_ids detected in product.csv")
        
    return df


def load_queries(path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load WANDS query.csv.
    
    Args:
        path: Optional override path. Defaults to config.QUERY_FILE.
        
    Returns:
        pd.DataFrame containing search queries with verified query_id.
    """
    file_path = path or QUERY_FILE
    if not file_path.exists():
        raise FileNotFoundError(f"Query file not found at: {file_path}")
        
    df = pd.read_csv(file_path, sep='\t', dtype={'query_id': int})
    
    # Assert integrity
    if 'query_id' not in df.columns or 'query' not in df.columns:
        raise ValueError("Missing 'query_id' or 'query' column in query.csv")
    if df['query_id'].duplicated().any():
        raise ValueError("Duplicate query_ids detected in query.csv")
        
    return df


def load_labels(path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load WANDS label.csv.
    
    Args:
        path: Optional override path. Defaults to config.LABEL_FILE.
        
    Returns:
        pd.DataFrame containing relevance judgements.
    """
    file_path = path or LABEL_FILE
    if not file_path.exists():
        raise FileNotFoundError(f"Label file not found at: {file_path}")
        
    df = pd.read_csv(
        file_path, 
        sep='\t', 
        dtype={'id': int, 'query_id': int, 'product_id': int, 'label': str}
    )
    
    expected_cols = {'id', 'query_id', 'product_id', 'label'}
    if not expected_cols.issubset(df.columns):
        raise ValueError(f"Missing required columns in label.csv: {expected_cols - set(df.columns)}")
        
    return df


def validate_relationships(
    products_df: pd.DataFrame, 
    queries_df: pd.DataFrame, 
    labels_df: pd.DataFrame
) -> Dict[str, Any]:
    """
    Validate relational integrity across products, queries, and labels.
    
    Returns:
        Dictionary containing validation statistics and integrity flags.
    """
    product_ids = set(products_df['product_id'])
    query_ids = set(queries_df['query_id'])
    label_product_ids = set(labels_df['product_id'])
    label_query_ids = set(labels_df['query_id'])
    
    invalid_products = label_product_ids - product_ids
    invalid_queries = label_query_ids - query_ids
    unjudged_products = product_ids - label_product_ids
    unjudged_queries = query_ids - label_query_ids
    
    dup_pairs = labels_df.duplicated(subset=['query_id', 'product_id'], keep=False)
    num_dup_rows = int(dup_pairs.sum())
    unique_dup_pairs = int(labels_df[dup_pairs][['query_id', 'product_id']].drop_duplicates().shape[0])
    
    validation_report = {
        'total_products': len(products_df),
        'total_queries': len(queries_df),
        'total_labels': len(labels_df),
        'foreign_key_valid': (len(invalid_products) == 0 and len(invalid_queries) == 0),
        'invalid_product_ids_in_labels': len(invalid_products),
        'invalid_query_ids_in_labels': len(invalid_queries),
        'unjudged_products_count': len(unjudged_products),
        'unjudged_queries_count': len(unjudged_queries),
        'duplicate_judgement_rows': num_dup_rows,
        'unique_duplicate_pairs': unique_dup_pairs
    }
    return validation_report


def load_all_data(
    product_path: Optional[Path] = None,
    query_path: Optional[Path] = None,
    label_path: Optional[Path] = None,
    validate: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convenience loader to fetch all datasets and optionally run integrity checks.
    """
    products = load_products(product_path)
    queries = load_queries(query_path)
    labels = load_labels(label_path)
    
    if validate:
        report = validate_relationships(products, queries, labels)
        if not report['foreign_key_valid']:
            raise ValueError(f"Relational integrity violation in WANDS dataset: {report}")
            
    return products, queries, labels


if __name__ == "__main__":
    p, q, l = load_all_data()
    rep = validate_relationships(p, q, l)
    print("Data Loader Validation Report:")
    for k, v in rep.items():
        print(f"  {k}: {v}")
