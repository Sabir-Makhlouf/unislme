"""Semantic parser for WIEN2k ``case.epsilon`` optical dielectric files."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from ..core.optics import OpticalData
from .generic import _columns_to_tensors, energy_unit_factor


def _detect_wien2k_unit(header_lines: list[str]) -> str:
    """Inspect WIEN2k header lines to detect eV, Ry, or Ha energy units."""
    joined = " ".join(header_lines).lower()
    if "[ry]" in joined or "(ry)" in joined or "rydberg" in joined or "energy_ry" in joined:
        return "Ry"
    if "[ha]" in joined or "(ha)" in joined or "hartree" in joined:
        return "Ha"
    return "eV"


def parse_wien2k(
    filepath: str | Path,
    eg: float = 0.0,
    eg_da: float | None = None,
    energy_unit: str = "auto",
) -> OpticalData:
    """Semantically parse a WIEN2k ``case.epsilon`` file without hardcoded skiprows.

    Automatically detects crystal symmetry component count:
    - 3 numeric columns -> Cubic (1 component: ``xx=yy=zz``)
    - 5 numeric columns -> Tetragonal / Hexagonal / Trigonal (2 components: ``xx=yy, zz``)
    - 7 (or more) numeric columns -> Orthorhombic (3 diagonal components: ``xx, yy, zz``)
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"WIEN2k epsilon file not found: '{path}'.")

    header_lines: list[str] = []
    numeric_rows: list[list[float]] = []

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped:
                continue
            if stripped[0] in ("#", "!", "%"):
                header_lines.append(stripped)
                continue
            cleaned = stripped.replace(",", " ").replace("D", "E").replace("d", "e")
            tokens = cleaned.split()
            if len(tokens) < 3:
                header_lines.append(stripped)
                continue
            try:
                vals = [float(tok) for tok in tokens]
            except ValueError:
                header_lines.append(stripped)
                continue
            numeric_rows.append(vals)

    if len(numeric_rows) < 2:
        raise ValueError(
            f"WIEN2k file '{path}' contains fewer than 2 valid dielectric data rows."
        )

    # Group by most frequent row width (handles trailing footer/metadata lines)
    widths = [len(r) for r in numeric_rows]
    target_width = max(set(widths), key=widths.count)
    table = np.asarray([r for r in numeric_rows if len(r) == target_width], dtype=np.float64)

    if target_width in (3, 5, 7):
        selected = table
    elif target_width > 7:
        # Take E plus first three (Re, Im) pairs
        selected = table[:, :7]
    else:
        raise ValueError(
            f"Unsupported WIEN2k column count ({target_width}) in '{path}'. "
            "Expected 3 (cubic), 5 (tetragonal/hexagonal), or 7 (orthorhombic) columns."
        )

    energy, eps_real, eps_imag = _columns_to_tensors(selected)

    unit = _detect_wien2k_unit(header_lines) if energy_unit.lower() == "auto" else energy_unit
    energy = energy * energy_unit_factor(unit)

    header_text = " ".join(header_lines).lower()
    has_no_intraband = (
        "no intraband" in header_text
        or "without intraband" in header_text
        or "no drude" in header_text
    )
    has_intraband = (
        not has_no_intraband
        and ("intraband" in header_text or "drude" in header_text)
    )
    if has_intraband:
        warnings.warn(
            "WIEN2k header indicates Drude/intraband contributions added (metallic response); "
            "verify that the target material is semiconducting before running SLME.",
            UserWarning,
            stacklevel=2,
        )

    low_e_mask = energy <= 0.5
    if np.any(low_e_mask) and np.any(eps_real[low_e_mask] < 0.0):
        warnings.warn(
            "Negative low-energy real dielectric permittivity (eps_real < 0 for E <= 0.5 eV) "
            "detected in WIEN2k file, indicating metallic/Drude behavior.",
            UserWarning,
            stacklevel=2,
        )

    gap = float(eg)
    gap_da = gap if eg_da is None else float(eg_da)
    return OpticalData(
        energy=energy,
        eps_real=eps_real,
        eps_imag=eps_imag,
        eg=gap,
        eg_da=gap_da,
    )
