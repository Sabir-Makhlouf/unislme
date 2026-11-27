"""DFT optical-output parsers and extensible registry for UniSLME."""

from .generic import parse_generic
from .qe import parse_qe
from .registry import PARSER_REGISTRY, get_parser, list_parsers, parse_optical_file, register_parser
from .vasp import parse_vasp
from .wien2k import parse_wien2k

register_parser("wien2k", parse_wien2k)
register_parser("vasp", parse_vasp)
register_parser("qe", parse_qe)
register_parser("generic", parse_generic)

__all__ = [
    "PARSER_REGISTRY",
    "get_parser",
    "list_parsers",
    "parse_generic",
    "parse_optical_file",
    "parse_qe",
    "parse_vasp",
    "parse_wien2k",
    "register_parser",
]
