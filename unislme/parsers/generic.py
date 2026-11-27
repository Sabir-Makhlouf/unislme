"""Generic text/CSV parser for arbitrary DFT optical dielectric outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import constants

from ..core.optics import OpticalData

_RY_TO_EV = float(constants.physical_constants["Rydberg constant times hc in eV"][0])
_HA_TO_EV = float(constants.physical_constants["Hartree energy in eV"][0])

_UNIT_FACTORS: dict[str, float] = {
    "ev": 1.0,
    "ry": _RY_TO_EV,
    "ryd": _RY_TO_EV,
    "rydberg": _RY_TO_EV,
    "ha": _HA_TO_EV,
    "hartree": _HA_TO_EV,
    "au": _HA_TO_EV,
}


def energy_unit_factor(energy_unit: str = "eV") -> float:
    """Return multiplicative factor converting ``energy_unit`` to electron-volts (eV)."""
    key = energy_unit.strip().lower()
    if key not in _UNIT_FACTORS:
        raise ValueError(
            f"Unsupported energy_unit '{energy_unit}'. Expected one of eV, Ry, Ha."
        )
    return _UNIT_FACTORS[key]


def parse_cols_spec(cols: str | Sequence[int]) -> tuple[int, ...]:
    """Parse column index specification from string (e.g. '0,1,2') or sequence."""
    if isinstance(cols, str):
        parts = [p.strip() for p in cols.split(",") if p.strip()]
        indices = tuple(int(p) for p in parts)
    else:
        indices = tuple(int(c) for c in cols)
    if len(indices) not in (3, 5, 7):
        raise ValueError(
            f"cols must specify 3 (E,Re,Im), 5 (E,Re_x,Im_x,Re_z,Im_z), or "
            f"7 (E,Re_x,Im_x,Re_y,Im_y,Re_z,Im_z) column indices; got {indices}."
        )
    if any(i < 0 for i in indices):
        raise ValueError(f"Column indices must be non-negative, got {indices}.")
    return indices


def _load_numeric_rows(path: Path) -> np.ndarray:
    """Semantically load numeric tabular rows from a whitespace/CSV file."""
    if not path.is_file():
        raise FileNotFoundError(f"Optical input file not found: '{path}'.")

    rows: list[list[float]] = []
    expected_ncols: int | None = None
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped or stripped[0] in ("#", "!", "%", "/"):
                continue
            # Handle Fortran D exponents and CSV/semicolon delimiters
            cleaned = (
                stripped.replace(",", " ")
                .replace(";", " ")
                .replace("\t", " ")
                .replace("D", "E")
                .replace("d", "e")
            )
            tokens = cleaned.split()
            try:
                vals = [float(tok) for tok in tokens]
            except ValueError:
                continue
            if len(vals) < 2:
                continue
            if expected_ncols is None:
                expected_ncols = len(vals)
            if len(vals) == expected_ncols:
                rows.append(vals)

    if len(rows) < 2:
        raise ValueError(f"File '{path}' contains fewer than 2 valid numeric rows.")
    return np.asarray(rows, dtype=np.float64)


def _columns_to_tensors(
    selected: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map 3-, 5-, or 7-column dielectric array into ``(energy, eps_real, eps_imag)``."""
    ncols = selected.shape[1]
    energy = selected[:, 0]
    if ncols == 3:
        re = selected[:, 1]
        im = selected[:, 2]
        eps_real = np.column_stack([re, re, re])
        eps_imag = np.column_stack([im, im, im])
    elif ncols == 5:
        re_x, im_x, re_z, im_z = (
            selected[:, 1],
            selected[:, 2],
            selected[:, 3],
            selected[:, 4],
        )
        eps_real = np.column_stack([re_x, re_x, re_z])
        eps_imag = np.column_stack([im_x, im_x, im_z])
    elif ncols == 7:
        eps_real = np.column_stack([selected[:, 1], selected[:, 3], selected[:, 5]])
        eps_imag = np.column_stack([selected[:, 2], selected[:, 4], selected[:, 6]])
    else:
        raise ValueError(f"Expected 3, 5, or 7 selected columns, got {ncols}.")
    return energy, eps_real, eps_imag


def parse_generic(
    filepath: str | Path,
    cols: str | Sequence[int] = (0, 1, 2),
    energy_unit: str = "eV",
    eg: float = 0.0,
    eg_da: float | None = None,
) -> OpticalData:
    """Parse any whitespace/CSV optical dielectric file by column indices.

    Parameters
    ----------
    filepath : str or Path
        Input text/CSV file path.
    cols : str or sequence of int, default (0, 1, 2)
        Zero-based column indices for ``(E, Re, Im)``, ``(E, Re_x, Im_x, Re_z, Im_z)``,
        or ``(E, Re_x, Im_x, Re_y, Im_y, Re_z, Im_z)``.
    energy_unit : {'eV', 'Ry', 'Ha'}, default 'eV'
        Input photon energy unit; converted to eV automatically.
    eg : float, default 0.0
        Fundamental band gap in eV.
    eg_da : float or None, default None
        Direct-allowed band gap in eV; defaults to ``eg``.
    """
    path = Path(filepath)
    indices = parse_cols_spec(cols)
    table = _load_numeric_rows(path)

    max_col = max(indices)
    if max_col >= table.shape[1]:
        raise ValueError(
            f"Requested column index {max_col} exceeds table width {table.shape[1]} in '{path}'."
        )

    selected = table[:, list(indices)]
    energy, eps_real, eps_imag = _columns_to_tensors(selected)
    energy = energy * energy_unit_factor(energy_unit)

    gap = float(eg)
    gap_da = gap if eg_da is None else float(eg_da)
    return OpticalData(
        energy=energy,
        eps_real=eps_real,
        eps_imag=eps_imag,
        eg=gap,
        eg_da=gap_da,
    )
