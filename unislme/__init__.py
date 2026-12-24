"""unislme -- WIEN2k-native SLME and extended detailed-balance PV analysis.

Author : Dr. Sabir Makhlouf (sabir.makhlouf@gmail.com), LMSSEF Laboratory,
         University of Larbi Ben M'hidi, Oum El Bouaghi 04000, Algeria
License: MIT   DOI: 10.5281/zenodo.25614824
"""
__version__ = "0.2.0"
__author__ = "Sabir Makhlouf"
__doi__ = "10.5281/zenodo.25614824"

CITATION = (
    "S. Makhlouf, unislme v0.2.0: WIEN2k-native Spectroscopic Limited Maximum Efficiency (SLME) "
    "and extended detailed-balance photovoltaic analysis, Zenodo (2026). "
    "https://doi.org/10.5281/zenodo.25614824"
)
BIBTEX = """@software{makhlouf_unislme_2026,
  author    = {Makhlouf, Sabir},
  title     = {unislme: WIEN2k-native SLME and extended detailed-balance PV analysis},
  version   = {0.2.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25614824},
  url       = {https://github.com/Sabir-Makhlouf/unislme}
}"""

from .core import (  # noqa: E402,F401
    SLMEResult, ValidationReport, apply_scissor, calculate_slme, load_spectrum, optical_constants,
    sq_limit_analytic, sq_limit_numeric, sweep_2d, validate_optical_data,
)
from .parsers import load_wien2k_folder, parse_epsilon  # noqa: E402,F401
from .material import prepare_material  # noqa: E402,F401
