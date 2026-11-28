"""
constraint_extractor.py
------------------------
Rule-based query constraint extractor for SpecMatch.

Extracts explicit user requirements from e-commerce search queries:
  - Color (e.g., 'black', 'navy', 'turquoise', 'blk')
  - Material (e.g., 'acrylic', 'wood', 'leather', 'porcelain')
  - Size / Sizing category (e.g., 'king', 'queen', 'twin', 'twin xl')
  - Dimension / Measurement (e.g., '18x18', '24 inches', '3 1/2 inch')
  - Count / Component (e.g., '5 drawer', '4 light')
  - Brand (e.g., 'by guilford', 'moen', 'kohler', 'delta')

Operates deterministically using curated lexicons, regular expressions, and syntactic patterns.
"""

import sys
import os
import re
import json
from typing import List, Dict, Any, Optional

# Ensure project root is on sys.path
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import OUTPUTS_DIR


# ---------------------------------------------------------------------------
# Lexicons & Normalization Dictionaries
# ---------------------------------------------------------------------------

COLOR_SYNONYMS: Dict[str, str] = {
    # Slang & abbreviations
    "blk": "black",
    "wht": "white",
    "gry": "gray",
    "grey": "gray",
    # Specific shades mapped to canonical names
    "navy": "navy",
    "espresso": "espresso",
    "charcoal": "charcoal",
    "ivory": "ivory",
    "cream": "cream",
    "gold": "gold",
    "rose gold": "rose gold",
    "chrome": "chrome",
    "silver": "silver",
    "bronze": "bronze",
    "champagne bronze": "bronze",
    "brass": "brass",
    "turquoise": "turquoise",
    "teal": "teal",
    "burnt orange": "orange",
    "matte black": "black",
    "driftwood": "driftwood",
    "walnut": "walnut",
    "cherry": "cherry",
    "oak": "oak",
    "mahogany": "mahogany",
    "clear": "clear",
    # Standard colors
    "white": "white",
    "black": "black",
    "gray": "gray",
    "brown": "brown",
    "blue": "blue",
    "beige": "beige",
    "green": "green",
    "red": "red",
    "pink": "pink",
    "yellow": "yellow",
    "orange": "orange",
    "purple": "purple",
}

MATERIAL_SYNONYMS: Dict[str, str] = {
    "wooden": "wood",
    "solid wood": "wood",
    "wood": "wood",
    "metallic": "metal",
    "metal": "metal",
    "plastic": "plastic",
    "glass": "glass",
    "acrylic": "acrylic",
    "leather": "leather",
    "faux leather": "faux leather",
    "pleather": "faux leather",
    "velvet": "velvet",
    "cotton": "cotton",
    "linen": "linen",
    "wool": "wool",
    "ceramic": "ceramic",
    "porcelain": "porcelain",
    "marble": "marble",
    "granite": "stone",
    "stone": "stone",
    "bamboo": "bamboo",
    "rattan": "wicker",
    "wicker": "wicker",
    "cast iron": "iron",
    "iron": "iron",
    "steel": "steel",
    "stainless steel": "stainless steel",
    "brass": "brass",
    "bronze": "bronze",
    "copper": "copper",
    "microfiber": "microfiber",
    "polyester": "polyester",
}

SIZE_CATEGORIES: Dict[str, str] = {
    "california king": "cal king",
    "cal king": "cal king",
    "king": "king",
    "queen": "queen",
    "full": "full",
    "twin xl": "twin xl",
    "twin": "twin",
}

KNOWN_BRANDS: List[str] = [
    "moen", "guilford", "kohler", "delta", "dewalt", "bosch", "dyson",
    "kitchenaid", "craftsman", "stanley", "ge", "whirlpool", "samsung",
    "lg", "allmodern", "laurel foundry", "breville", "nespresso"
]


# ---------------------------------------------------------------------------
# Extraction Logic
# ---------------------------------------------------------------------------

def extract_constraints(query: str, query_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Extract all explicit constraints from a query string.
    
    Returns a list of structured constraint dicts:
      {
        'attribute': str,
        'original_phrase': str,
        'normalized_value': str or numeric or dict,
        'operator': str,
        'extraction_method': str,
        'confidence': float
      }
    """
    q_lower = query.lower().strip()
    constraints: List[Dict[str, Any]] = []
    
    # 1. Brand Extraction
    # Rule A: Pattern 'by <brand>' (e.g., 'dresser by guilford')
    m_by = re.search(r'\bby\s+([a-z0-9\s]+?)(?:\s+with|\s*$)', q_lower)
    if m_by:
        brand_candidate = m_by.group(1).strip()
        # Ensure it's not a prepositional phrase like 'by storage' or 'side by side'
        if brand_candidate and brand_candidate not in {"storage", "side"}:
            constraints.append({
                "attribute": "brand",
                "original_phrase": brand_candidate,
                "normalized_value": brand_candidate,
                "operator": "EQUALS",
                "extraction_method": "rule_by_prefix",
                "confidence": 0.90
            })
    
    # Rule B: Direct known brand prefix/token (if not already matched via 'by')
    if not any(c["attribute"] == "brand" for c in constraints):
        for kb in sorted(KNOWN_BRANDS, key=len, reverse=True):
            if re.search(r'\b' + re.escape(kb) + r'\b', q_lower):
                constraints.append({
                    "attribute": "brand",
                    "original_phrase": kb,
                    "normalized_value": kb,
                    "operator": "EQUALS",
                    "extraction_method": "lexicon_known_brand",
                    "confidence": 0.95
                })
                break
                
    # 2. Size Category Extraction (e.g., 'king', 'queen', 'twin xl')
    for sz_phrase, sz_norm in sorted(SIZE_CATEGORIES.items(), key=lambda x: len(x[0]), reverse=True):
        if re.search(r'\b' + re.escape(sz_phrase) + r'\b', q_lower):
            constraints.append({
                "attribute": "size_category",
                "original_phrase": sz_phrase,
                "normalized_value": sz_norm,
                "operator": "EQUALS",
                "extraction_method": "lexicon_size_category",
                "confidence": 0.95
            })
            break  # Only one primary size category per query
            
    # 3. Numeric Count / Component Extraction (e.g., '5 drawer', '4 light', '3 tier')
    m_count = re.search(r'\b(\d+)\s*(drawer|tier|light|piece|bulb)s?\b', q_lower)
    if m_count:
        num_val = int(m_count.group(1))
        comp_type = m_count.group(2)
        constraints.append({
            "attribute": f"{comp_type}_count",
            "original_phrase": m_count.group(0),
            "normalized_value": num_val,
            "operator": "EQUALS",
            "extraction_method": "regex_numeric_count",
            "confidence": 0.95
        })

    # 4. Dimension Extraction
    # Pattern A: 2D dimensions like '18x18' or '18 x 18'
    m_2d = re.search(r'\b(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)\b', q_lower)
    if m_2d:
        w_val = float(m_2d.group(1))
        d_val = float(m_2d.group(2))
        constraints.append({
            "attribute": "dimension",
            "original_phrase": m_2d.group(0),
            "normalized_value": {"width": w_val, "depth": d_val},
            "operator": "APPROX_EQUALS",
            "extraction_method": "regex_2d_dimensions",
            "confidence": 0.95
        })
    else:
        # Pattern B: Single dimension like '24 inches height' or '3 1/2 inch'
        m_frac = re.search(r'\b(\d+)\s+(\d+/\d+)\s*(?:inch|inches|\"|\'|ft|foot|feet)\b', q_lower)
        if m_frac:
            base = float(m_frac.group(1))
            num, den = m_frac.group(2).split('/')
            val = base + float(num) / float(den)
            constraints.append({
                "attribute": "dimension",
                "original_phrase": m_frac.group(0),
                "normalized_value": val,
                "operator": "APPROX_EQUALS",
                "extraction_method": "regex_fractional_dimension",
                "confidence": 0.90
            })
        else:
            m_1d = re.search(r'\b(\d+(?:\.\d+)?)\s*(?:inch|inches|\"|ft|foot|feet)\b', q_lower)
            if m_1d:
                val = float(m_1d.group(1))
                constraints.append({
                    "attribute": "dimension",
                    "original_phrase": m_1d.group(0),
                    "normalized_value": val,
                    "operator": "APPROX_EQUALS",
                    "extraction_method": "regex_linear_dimension",
                    "confidence": 0.90
                })

    # 5. Color Extraction (longest phrase first to catch compounds like 'rose gold', 'burnt orange')
    extracted_color_words = set()
    for raw_c, norm_c in sorted(COLOR_SYNONYMS.items(), key=lambda x: len(x[0]), reverse=True):
        if re.search(r'\b' + re.escape(raw_c) + r'\b', q_lower):
            # Check if this phrase is a subset of an already extracted longer color
            if not any(raw_c in ec for ec in extracted_color_words):
                constraints.append({
                    "attribute": "color",
                    "original_phrase": raw_c,
                    "normalized_value": norm_c,
                    "operator": "EQUALS",
                    "extraction_method": "lexicon_color",
                    "confidence": 0.95
                })
                extracted_color_words.add(raw_c)

    # 6. Material Extraction (longest phrase first to catch 'stainless steel', 'solid wood')
    extracted_mat_words = set()
    for raw_m, norm_m in sorted(MATERIAL_SYNONYMS.items(), key=lambda x: len(x[0]), reverse=True):
        if re.search(r'\b' + re.escape(raw_m) + r'\b', q_lower):
            # Avoid duplicate matching (e.g. 'wood' when 'solid wood' already matched)
            if not any(raw_m in em for em in extracted_mat_words):
                constraints.append({
                    "attribute": "material",
                    "original_phrase": raw_m,
                    "normalized_value": norm_m,
                    "operator": "EQUALS",
                    "extraction_method": "lexicon_material",
                    "confidence": 0.95
                })
                extracted_mat_words.add(raw_m)
                
    return constraints


def process_all_queries(queries_df) -> Dict[str, Any]:
    """
    Process all queries in WANDS and generate a structured JSON-compatible dataset of constraints.
    """
    results = {}
    stats = {
        "total_queries": len(queries_df),
        "queries_with_constraints": 0,
        "total_constraints_extracted": 0,
        "by_attribute": {}
    }
    
    for _, row in queries_df.iterrows():
        qid = int(row["query_id"])
        qtext = str(row["query"])
        qclass = str(row.get("query_class", ""))
        
        extracted = extract_constraints(qtext, query_id=qid)
        has_constr = len(extracted) > 0
        
        if has_constr:
            stats["queries_with_constraints"] += 1
            stats["total_constraints_extracted"] += len(extracted)
            for c in extracted:
                attr = c["attribute"]
                stats["by_attribute"][attr] = stats["by_attribute"].get(attr, 0) + 1
                
        results[str(qid)] = {
            "query_id": qid,
            "raw_query": qtext,
            "query_class": qclass,
            "has_constraints": has_constr,
            "constraint_count": len(extracted),
            "constraints": extracted
        }
        
    return {
        "metadata": {
            "version": "1.0",
            "stats": stats
        },
        "queries": results
    }


def save_extracted_constraints(data: Dict[str, Any], output_path: Optional[str] = None) -> str:
    """Save extracted constraints to JSON file."""
    if output_path is None:
        output_path = os.path.join(str(OUTPUTS_DIR), "extracted_constraints.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return output_path


if __name__ == "__main__":
    from src.data_loader import load_queries
    
    print("Loading WANDS queries...")
    queries_df = load_queries()
    print(f"Loaded {len(queries_df)} queries.")
    
    print("Extracting constraints...")
    data = process_all_queries(queries_df)
    
    out_file = save_extracted_constraints(data)
    print(f"Saved constraints to: {out_file}")
    
    stats = data["metadata"]["stats"]
    print("\nExtraction Summary:")
    print(f"  Total queries: {stats['total_queries']}")
    print(f"  Queries with constraints: {stats['queries_with_constraints']} ({stats['queries_with_constraints']/stats['total_queries']*100:.1f}%)")
    print(f"  Total constraints: {stats['total_constraints_extracted']}")
    print("  Attribute breakdown:")
    for attr, cnt in sorted(stats["by_attribute"].items(), key=lambda x: x[1], reverse=True):
        print(f"    {attr:<20}: {cnt}")

