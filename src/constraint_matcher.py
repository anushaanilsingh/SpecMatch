"""
constraint_matcher.py
---------------------
Three-state product-constraint matcher for SpecMatch:
  - SATISFIED: Explicit match in structured product_features or unambiguous product_name phrase.
  - VIOLATED: Explicitly conflicting metadata exists for the constrained attribute.
  - UNKNOWN: The attribute is completely absent from structured metadata and title/description.
             (Never penalized as a violation).

Handles:
  - Color (via structured keys: color, finish, basecolor, and text fallback)
  - Material (via primarymaterial, framematerial, material, topmaterial, etc.)
  - Size Category (king, queen, twin, etc. via headboardtype/bedsize and text)
  - Dimensions (width, height, depth tolerance checks)
  - Numeric Count (number of drawers, lights, pieces)
  - Brand (brand, manufacturerproductname, and product_name prefix)
"""

import sys
import os
import re
from typing import Dict, Any, Tuple, Optional, Set

# Ensure project root is on sys.path
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.constraint_extractor import COLOR_SYNONYMS, MATERIAL_SYNONYMS, SIZE_CATEGORIES


# Three-state status constants
SATISFIED = "SATISFIED"
VIOLATED = "VIOLATED"
UNKNOWN = "UNKNOWN"


def parse_product_features(feat_str: Any) -> Dict[str, str]:
    """
    Parse the pipe-delimited key:value pairs of product_features into a lowercase dict.
    Example: 'color : white | primarymaterial : wood' -> {'color': 'white', 'primarymaterial': 'wood'}
    """
    if not isinstance(feat_str, str) or not feat_str.strip():
        return {}
    features = {}
    for item in feat_str.split('|'):
        if ':' in item:
            k, v = item.split(':', 1)
            k_clean = k.strip().lower()
            v_clean = v.strip().lower()
            if k_clean and v_clean:
                features[k_clean] = v_clean
    return features


class ConstraintMatcher:
    """Evaluates constraints against parsed product metadata using three-state logic."""

    @staticmethod
    def match_color(constraint_val: str, features: Dict[str, str], name: str, desc: str) -> str:
        """
        Evaluate a color constraint against a product.
        """
        target_color = constraint_val.lower()
        
        # 1. Check primary structured keys
        color_keys = ['color', 'finish', 'basecolor', 'primarycolor', 'metalfinishapplication', 'countertopfinish']
        structured_colors = []
        for k in color_keys:
            if k in features:
                structured_colors.append(features[k])
                
        if structured_colors:
            combined_struct = " ".join(structured_colors)
            # Check if target color appears in structured colors
            if re.search(r'\b' + re.escape(target_color) + r'\b', combined_struct):
                return SATISFIED
            
            # Check if any other recognized canonical color is present
            known_colors = set(COLOR_SYNONYMS.values())
            present_other_colors = [c for c in known_colors if c != target_color and re.search(r'\b' + re.escape(c) + r'\b', combined_struct)]
            if present_other_colors:
                return VIOLATED
            # If structured field has unknown text that doesn't match
            return VIOLATED

        # 2. Fallback to product_name
        name_lower = name.lower()
        if re.search(r'\b' + re.escape(target_color) + r'\b', name_lower):
            return SATISFIED
            
        # Check if product name explicitly mentions a different conflicting primary color
        primary_colors = {"white", "black", "gray", "brown", "blue", "green", "red", "yellow", "orange", "pink", "purple"}
        if target_color in primary_colors:
            other_primary = [c for c in primary_colors if c != target_color and re.search(r'\b' + re.escape(c) + r'\b', name_lower)]
            if other_primary:
                return VIOLATED

        # 3. If neither structured nor title mentions color
        return UNKNOWN

    @staticmethod
    def match_material(constraint_val: str, features: Dict[str, str], name: str, desc: str) -> str:
        """
        Evaluate a material constraint against a product.
        """
        target_mat = constraint_val.lower()
        
        # 1. Check structured material keys
        mat_keys = ['primarymaterial', 'framematerial', 'material', 'topmaterial', 'upholsterymaterial', 'doormaterialdetails']
        structured_mats = []
        for k in mat_keys:
            if k in features:
                structured_mats.append(features[k])
                
        if structured_mats:
            combined_struct = " ".join(structured_mats)
            if re.search(r'\b' + re.escape(target_mat) + r'\b', combined_struct):
                return SATISFIED
                
            # If target is wood, check for solid wood, manufactured wood, etc.
            if target_mat == "wood" and any(w in combined_struct for w in ["wood", "pine", "oak", "walnut", "mdf"]):
                return SATISFIED
                
            # Conflicting material explicitly listed
            major_materials = {"wood", "metal", "glass", "plastic", "leather", "fabric", "ceramic", "acrylic"}
            if target_mat in major_materials:
                other_mats = [m for m in major_materials if m != target_mat and re.search(r'\b' + re.escape(m) + r'\b', combined_struct)]
                if other_mats:
                    return VIOLATED
            return VIOLATED

        # 2. Fallback to product_name
        name_lower = name.lower()
        if re.search(r'\b' + re.escape(target_mat) + r'\b', name_lower):
            return SATISFIED
            
        return UNKNOWN

    @staticmethod
    def match_size_category(constraint_val: str, features: Dict[str, str], name: str) -> str:
        """
        Evaluate bed/furniture size category (king, queen, twin, etc.).
        """
        target_size = constraint_val.lower()
        combined_text = (name + " " + " ".join(features.values())).lower()
        
        # Check if target size is mentioned
        if re.search(r'\b' + re.escape(target_size) + r'\b', combined_text):
            return SATISFIED
            
        # Check if a conflicting size is explicitly stated
        conflicting = [s for s in ["king", "queen", "twin", "full"] if s != target_size and re.search(r'\b' + re.escape(s) + r'\b', combined_text)]
        if conflicting:
            return VIOLATED
            
        return UNKNOWN

    @staticmethod
    def match_numeric_count(attr_name: str, target_val: int, features: Dict[str, str], name: str) -> str:
        """
        Evaluate drawer_count, light_count, etc.
        """
        # Look for explicit key in features (e.g., 'numberofdrawers', 'numberoflights')
        comp_type = attr_name.replace("_count", "")
        feature_key = f"numberof{comp_type}s"
        
        if feature_key in features:
            try:
                prod_num = int(re.search(r'\d+', features[feature_key]).group(0))
                return SATISFIED if prod_num == target_val else VIOLATED
            except Exception:
                pass
                
        # Fallback to product_name
        m_name = re.search(r'\b(\d+)\s*' + re.escape(comp_type) + r's?\b', name.lower())
        if m_name:
            prod_num = int(m_name.group(1))
            return SATISFIED if prod_num == target_val else VIOLATED
            
        return UNKNOWN

    @staticmethod
    def match_dimension(norm_dim: Any, features: Dict[str, str], name: str) -> str:
        """
        Evaluate dimensions (e.g., 2D width x depth or 1D height/width).
        """
        if isinstance(norm_dim, dict):
            # 2D dimension check (e.g., width & depth)
            req_w = norm_dim.get("width")
            req_d = norm_dim.get("depth")
            
            # Check features
            w_str = features.get("overallwidth-sidetoside")
            d_str = features.get("overalldepth-fronttoback")
            
            if w_str and d_str:
                try:
                    w_num = float(re.search(r'\d+(?:\.\d+)?', w_str).group(0))
                    d_num = float(re.search(r'\d+(?:\.\d+)?', d_str).group(0))
                    # Allow 15% tolerance
                    if abs(w_num - req_w) / req_w <= 0.15 and abs(d_num - req_d) / req_d <= 0.15:
                        return SATISFIED
                    else:
                        return VIOLATED
                except Exception:
                    pass
            # Title fallback
            m_2d = re.search(r'\b(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)\b', name.lower())
            if m_2d:
                w_num = float(m_2d.group(1))
                d_num = float(m_2d.group(2))
                if abs(w_num - req_w) / req_w <= 0.15 and abs(d_num - req_d) / req_d <= 0.15:
                    return SATISFIED
                return VIOLATED
                
            return UNKNOWN

        elif isinstance(norm_dim, (int, float)):
            # 1D linear dimension check
            req_val = float(norm_dim)
            dim_strings = [features.get("overallwidth-sidetoside", ""), features.get("overallheight-toptobottom", ""), features.get("overalldepth-fronttoback", "")]
            extracted_vals = []
            for ds in dim_strings:
                m = re.search(r'\d+(?:\.\d+)?', ds)
                if m:
                    extracted_vals.append(float(m.group(0)))
            if extracted_vals:
                if any(abs(v - req_val) / req_val <= 0.15 for v in extracted_vals):
                    return SATISFIED
            # Name fallback
            m_name = re.search(r'\b' + re.escape(str(int(req_val) if req_val.is_integer() else req_val)) + r'\s*(?:inch|inches|\"|\')\b', name.lower())
            if m_name:
                return SATISFIED
            return UNKNOWN

        return UNKNOWN

    @staticmethod
    def match_brand(target_brand: str, features: Dict[str, str], name: str) -> str:
        """
        Evaluate brand requirement.
        """
        b_lower = target_brand.lower().strip()
        # Brand in product features
        if "brand" in features and b_lower in features["brand"]:
            return SATISFIED
        if "manufacturerproductname" in features and b_lower in features["manufacturerproductname"]:
            return SATISFIED
            
        # Brand in product_name
        name_lower = name.lower()
        if re.search(r'\b' + re.escape(b_lower) + r'\b', name_lower):
            return SATISFIED
            
        return UNKNOWN

    @classmethod
    def evaluate_constraint(cls, constraint: Dict[str, Any], product_row: Any) -> str:
        """
        Dispatch a single constraint to the appropriate matcher.
        Returns SATISFIED, VIOLATED, or UNKNOWN.
        """
        attr = constraint["attribute"]
        norm_val = constraint["normalized_value"]
        
        # Extract product fields
        feat_raw = getattr(product_row, "product_features", "")
        name = str(getattr(product_row, "product_name", ""))
        desc = str(getattr(product_row, "product_description", ""))
        
        features = parse_product_features(feat_raw)
        
        if attr == "color":
            return cls.match_color(str(norm_val), features, name, desc)
        elif attr == "material":
            return cls.match_material(str(norm_val), features, name, desc)
        elif attr == "size_category":
            return cls.match_size_category(str(norm_val), features, name)
        elif attr.endswith("_count"):
            return cls.match_numeric_count(attr, int(norm_val), features, name)
        elif attr == "dimension":
            return cls.match_dimension(norm_val, features, name)
        elif attr == "brand":
            return cls.match_brand(str(norm_val), features, name)
        else:
            return UNKNOWN

    @classmethod
    def evaluate_all(cls, constraints: list, product_row: Any) -> Dict[str, Any]:
        """
        Evaluate all constraints of a query against a product.
        Returns summary dictionary:
          {
            'statuses': [status1, status2, ...],
            'is_all_satisfied': bool,
            'has_violation': bool,
            'is_unknown': bool,
            'score_delta': float
          }
        """
        if not constraints:
            return {
                "statuses": [],
                "is_all_satisfied": True,
                "has_violation": False,
                "is_unknown": False,
                "score_delta": 0.0
            }
            
        statuses = [cls.evaluate_constraint(c, product_row) for c in constraints]
        
        num_c = len(statuses)
        num_sat = statuses.count(SATISFIED)
        num_vio = statuses.count(VIOLATED)
        
        # Soft penalty calculation (as proposed in design doc)
        # w_sat = 0.10, w_pen = 0.35
        score_delta = (0.10 * num_sat - 0.35 * num_vio) / num_c
        
        return {
            "statuses": statuses,
            "is_all_satisfied": (num_sat == num_c),
            "has_violation": (num_vio > 0),
            "is_unknown": (num_vio == 0 and num_sat < num_c),
            "score_delta": score_delta
        }

