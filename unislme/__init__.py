"""UniSLME: Unified SLME and Photovoltaic Post-Processor for DFT Codes."""

__version__ = "0.1.0"
__author__ = "Dr. Sabir Makhlouf"
__email__ = "sabir.makhlouf@gmail.com"

from .core import (
    OpticalData,
    OpticalProperties,
    SLMEResult,
    SweepResult,
    calculate_slme,
    compute_optical_constants,
    compute_optical_properties,
    load_spectrum,
    run_2d_sweep,
    validate_optical_data,
)
from .parsers import (
    PARSER_REGISTRY,
    get_parser,
    list_parsers,
    parse_generic,
    parse_optical_file,
    parse_qe,
    parse_vasp,
    parse_wien2k,
    register_parser,
)

__all__ = [
    "PARSER_REGISTRY",
    "OpticalData",
    "OpticalProperties",
    "SLMEResult",
    "SweepResult",
    "__author__",
    "__email__",
    "__version__",
    "calculate_slme",
    "compute_optical_constants",
    "compute_optical_properties",
    "get_parser",
    "list_parsers",
    "load_spectrum",
    "parse_generic",
    "parse_optical_file",
    "parse_qe",
    "parse_vasp",
    "parse_wien2k",
    "register_parser",
    "run_2d_sweep",
    "validate_optical_data",
]
