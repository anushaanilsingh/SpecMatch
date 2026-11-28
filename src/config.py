"""
Project configuration module for SpecMatch.
Enforces CPU execution by default and standardizes project paths.
"""

import os
from pathlib import Path

# Force CPU execution across PyTorch and Hugging Face / Transformers
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "true"

# Determine project root dynamically
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent

# Standardized Directory Paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ANNOTATIONS_DIR = DATA_DIR / "annotations"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RESEARCH_DIR = PROJECT_ROOT / "research"

# Raw Data File Paths
PRODUCT_FILE = RAW_DATA_DIR / "product.csv"
QUERY_FILE = RAW_DATA_DIR / "query.csv"
LABEL_FILE = RAW_DATA_DIR / "label.csv"

# Hardware / Execution Settings
DEFAULT_DEVICE = "cpu"
RANDOM_SEED = 42

def get_device() -> str:
    """Return default compute device ('cpu')."""
    return DEFAULT_DEVICE

if __name__ == "__main__":
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Raw Data Directory: {RAW_DATA_DIR}")
    print(f"Default Compute Device: {get_device()}")
    print("Files exist check:")
    print(f"  product.csv: {PRODUCT_FILE.exists()}")
    print(f"  query.csv:   {QUERY_FILE.exists()}")
    print(f"  label.csv:   {LABEL_FILE.exists()}")

