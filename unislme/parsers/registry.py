"""Central parser registry for DFT optical dielectric file formats."""

from __future__ import annotations

from typing import Any, Callable

from ..core.optics import OpticalData

ParserFunc = Callable[..., OpticalData]

PARSER_REGISTRY: dict[str, ParserFunc] = {}


def register_parser(name: str, func: ParserFunc) -> ParserFunc:
    """Register an optical-data parser function under ``name`` (case-insensitive)."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Parser name cannot be empty.")
    if not callable(func):
        raise TypeError(f"Parser '{name}' must be callable.")
    PARSER_REGISTRY[key] = func
    return func


def get_parser(name: str) -> ParserFunc:
    """Retrieve a registered parser function by code/format name."""
    key = name.strip().lower()
    if key not in PARSER_REGISTRY:
        available = ", ".join(sorted(PARSER_REGISTRY.keys()))
        raise KeyError(
            f"Unknown DFT parser '{name}'. Registered parsers: [{available}]."
        )
    return PARSER_REGISTRY[key]


def list_parsers() -> list[str]:
    """Return sorted list of registered parser names."""
    return sorted(PARSER_REGISTRY.keys())


def parse_optical_file(code: str, *args: Any, **kwargs: Any) -> OpticalData:
    """Dispatch parsing to the registered parser for ``code``."""
    parser = get_parser(code)
    return parser(*args, **kwargs)
