"""Semantic XML parser for VASP ``vasprun.xml`` dielectric function outputs."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..core.optics import OpticalData


def _parse_dielectric_array(
    array_elem: ET.Element | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract ``(energy, xx, yy, zz)`` from a VASP ``<array>`` block."""
    if array_elem is None:
        raise ValueError("Missing <array> inside <dielectricfunction> block.")

    fields = [
        (f.text or "").strip().lower()
        for f in array_elem.findall("field")
    ]
    if fields:
        try:
            idx_e = fields.index("energy")
            idx_xx = fields.index("xx")
            idx_yy = fields.index("yy")
            idx_zz = fields.index("zz")
        except ValueError:
            idx_e, idx_xx, idx_yy, idx_zz = 0, 1, 2, 3
    else:
        idx_e, idx_xx, idx_yy, idx_zz = 0, 1, 2, 3

    rows: list[list[float]] = []
    for r_elem in array_elem.findall(".//set/r"):
        if not r_elem.text:
            continue
        vals = [float(tok) for tok in r_elem.text.split()]
        if len(vals) > max(idx_e, idx_xx, idx_yy, idx_zz):
            rows.append([vals[idx_e], vals[idx_xx], vals[idx_yy], vals[idx_zz]])

    if len(rows) < 2:
        raise ValueError("Dielectric <array> contains fewer than 2 data points.")

    arr = np.asarray(rows, dtype=np.float64)
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]


def _infer_band_gaps_from_vasprun(root: ET.Element) -> tuple[float, float] | None:
    """Attempt to infer ``(eg, eg_da)`` from VASP ``<eigenvalues>`` if present."""
    # Prefer the final calculation's eigenvalues block
    calc_elems = root.findall("calculation")
    eig_elem = None
    for calc in reversed(calc_elems):
        cand = calc.find("eigenvalues/array/set")
        if cand is not None:
            eig_elem = cand
            break
    if eig_elem is None:
        return None

    vbm = -np.inf
    cbm = np.inf
    min_direct = np.inf

    for spin_set in eig_elem.findall("set"):
        for kpt_set in spin_set.findall("set"):
            occ_eigs: list[float] = []
            unocc_eigs: list[float] = []
            for r_elem in kpt_set.findall("r"):
                if not r_elem.text:
                    continue
                parts = r_elem.text.split()
                if len(parts) < 2:
                    continue
                eig = float(parts[0])
                occ = float(parts[1])
                if occ >= 0.5:
                    occ_eigs.append(eig)
                else:
                    unocc_eigs.append(eig)
            if occ_eigs and unocc_eigs:
                kvbm = max(occ_eigs)
                kcbm = min(unocc_eigs)
                if kvbm > vbm:
                    vbm = kvbm
                if kcbm < cbm:
                    cbm = kcbm
                if (kcbm - kvbm) < min_direct:
                    min_direct = kcbm - kvbm

    if np.isfinite(vbm) and np.isfinite(cbm) and np.isfinite(min_direct):
        eg = max(0.0, float(cbm - vbm))
        eg_da = max(eg, float(min_direct))
        return eg, eg_da
    return None


def parse_vasp(
    filepath: str | Path,
    block_index: int = -1,
    eg: float | None = None,
    eg_da: float | None = None,
) -> OpticalData:
    """Parse VASP ``vasprun.xml`` for frequency-dependent dielectric tensor data.

    Parameters
    ----------
    filepath : str or Path
        Path to ``vasprun.xml``.
    block_index : int, default -1
        Index of the ``<dielectricfunction>`` XML block to extract (VASP outputs
        multiple blocks when computing both density-density and current-current
        or RPA/BSE dielectric responses; default ``-1`` selects the final block).
    eg : float or None, default None
        Fundamental band gap in eV. If ``None``, inferred from ``<eigenvalues>``
        when available (falling back to ``0.0``).
    eg_da : float or None, default None
        Direct-allowed band gap in eV. If ``None``, inferred alongside ``eg`` or
        set equal to ``eg``.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"VASP vasprun.xml file not found: '{path}'.")

    tree = ET.parse(path)
    root = tree.getroot()

    blocks = root.findall(".//dielectricfunction")
    if not blocks:
        raise ValueError(
            f"No <dielectricfunction> block found in '{path}'. "
            "Ensure LOPTICS = .TRUE. (or optical response) was enabled in VASP."
        )

    try:
        block = blocks[block_index]
    except IndexError as exc:
        raise IndexError(
            f"block_index={block_index} out of range for {len(blocks)} "
            f"<dielectricfunction> block(s) in '{path}'."
        ) from exc

    en_im, im_x, im_y, im_z = _parse_dielectric_array(block.find("imag/array"))
    en_re, re_x, re_y, re_z = _parse_dielectric_array(block.find("real/array"))

    if en_im.shape != en_re.shape or not np.allclose(en_im, en_re, atol=1e-4, rtol=1e-5):
        raise ValueError(
            f"Energy grids in <real> and <imag> dielectric blocks do not match in '{path}'."
        )

    eps_real = np.column_stack([re_x, re_y, re_z])
    eps_imag = np.column_stack([im_x, im_y, im_z])

    inferred = _infer_band_gaps_from_vasprun(root) if (eg is None or eg_da is None) else None
    if eg is None:
        gap = inferred[0] if inferred is not None else 0.0
    else:
        gap = float(eg)

    if eg_da is None:
        if eg is None and inferred is not None:
            gap_da = max(gap, inferred[1])
        else:
            gap_da = gap
    else:
        gap_da = float(eg_da)

    return OpticalData(
        energy=en_re,
        eps_real=eps_real,
        eps_imag=eps_imag,
        eg=gap,
        eg_da=gap_da,
    )
