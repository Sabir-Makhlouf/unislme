"""Parser for Quantum ESPRESSO ``epsilon.x`` outputs (``epsr_*.dat`` & ``epsi_*.dat``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.optics import OpticalData
from .generic import _load_numeric_rows, energy_unit_factor


def _resolve_epsi_path(epsr_path: Path, epsi_path: str | Path | None) -> Path:
    """Resolve ``epsi_*.dat`` automatically from ``epsr_*.dat`` when omitted."""
    if epsi_path is not None:
        return Path(epsi_path)
    name = epsr_path.name
    if "epsr" in name:
        candidate = epsr_path.with_name(name.replace("epsr", "epsi", 1))
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not infer epsi file from '{epsr_path}'. Pass epsi_path explicitly."
    )


def _extract_qe_components(table: np.ndarray, path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(energy, tensor_3col)`` from QE 2-col or 4-col ``eps*.dat`` table."""
    ncols = table.shape[1]
    energy = table[:, 0]
    if ncols == 2:
        comp = np.column_stack([table[:, 1], table[:, 1], table[:, 1]])
    elif ncols >= 4:
        comp = table[:, 1:4]
    else:
        raise ValueError(
            f"Unsupported column count ({ncols}) in QE dielectric file '{path}'. "
            "Expected 2 (E, eps) or >= 4 (E, eps_xx, eps_yy, eps_zz) columns."
        )
    return energy, comp


def parse_qe(
    epsr_path: str | Path,
    epsi_path: str | Path | None = None,
    eg: float = 0.0,
    eg_da: float | None = None,
    energy_unit: str = "eV",
    grid_tol: float = 1e-4,
) -> OpticalData:
    """Parse Quantum ESPRESSO ``epsilon.x`` real and imaginary dielectric files.

    Parameters
    ----------
    epsr_path : str or Path
        Path to ``epsr_*.dat`` (real part of dielectric tensor).
    epsi_path : str or Path or None, default None
        Path to ``epsi_*.dat`` (imaginary part). If ``None``, inferred by
        replacing ``epsr`` with ``epsi`` in ``epsr_path``.
    eg : float, default 0.0
        Fundamental band gap in eV.
    eg_da : float or None, default None
        Direct-allowed band gap in eV; defaults to ``eg``.
    energy_unit : {'eV', 'Ry', 'Ha'}, default 'eV'
        Energy column unit in QE files (``epsilon.x`` defaults to eV).
    grid_tol : float, default 1e-4
        Absolute tolerance (in converted eV) for verifying that ``epsr`` and
        ``epsi`` energy grids match.
    """
    p_real = Path(epsr_path)
    p_imag = _resolve_epsi_path(p_real, epsi_path)

    tbl_r = _load_numeric_rows(p_real)
    tbl_i = _load_numeric_rows(p_imag)

    en_r, eps_real = _extract_qe_components(tbl_r, p_real)
    en_i, eps_imag = _extract_qe_components(tbl_i, p_imag)

    scale = energy_unit_factor(energy_unit)
    en_r = en_r * scale
    en_i = en_i * scale

    if en_r.shape != en_i.shape or not np.allclose(en_r, en_i, atol=grid_tol, rtol=1e-5):
        raise ValueError(
            f"Energy grids in QE files '{p_real}' (len={en_r.size}) and "
            f"'{p_imag}' (len={en_i.size}) do not match within tolerance {grid_tol} eV."
        )

    gap = float(eg)
    gap_da = gap if eg_da is None else float(eg_da)
    return OpticalData(
        energy=en_r,
        eps_real=eps_real,
        eps_imag=eps_imag,
        eg=gap,
        eg_da=gap_da,
    )
