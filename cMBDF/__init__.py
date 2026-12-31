"""Periodic convolutional Many-Body Distribution Functionals (p-cMBDF)."""

import os as _os
import sys as _sys

_PKG_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _PKG_DIR not in _sys.path:
    _sys.path.insert(0, _PKG_DIR)

# Re-export core molecular symbols first so submodules doing `from cMBDF import ...` resolve cleanly
from .cMBDF import (
    get_convolutions,
    fcut,
    hermite_polynomial,
    generate_mbdf,
)
from .cMBDF_periodic import (
    generate_mbdf_periodic,
    get_cmbdf_periodic,
    get_convolutions_element_specific,
    generate_ewald_kspace_features,
    normalize_per_element,
)
from .cMBDF_upgrades import (
    valence_electrons,
    generate_multichem_features,
    generate_steinhardt_features,
    generate_twohop_pooling,
)
from .pcmbdf import generate_pcmbdf
from .featurizer import PCMBDFFeaturizer
from .pcmbdf_models import (
    pool_representations,
    ElementNormalizer,
    ElementConditionedLinear,
    InducingLocalKRR,
)

__all__ = [
    "generate_pcmbdf",
    "PCMBDFFeaturizer",
    "generate_mbdf_periodic",
    "get_cmbdf_periodic",
    "get_convolutions_element_specific",
    "generate_ewald_kspace_features",
    "generate_multichem_features",
    "generate_steinhardt_features",
    "generate_twohop_pooling",
    "valence_electrons",
    "normalize_per_element",
    "get_convolutions",
    "fcut",
    "hermite_polynomial",
    "generate_mbdf",
    "pool_representations",
    "ElementNormalizer",
    "ElementConditionedLinear",
    "InducingLocalKRR",
]
