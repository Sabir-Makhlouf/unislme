"""Core optical property calculations from complex dielectric tensors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import constants

from .validator import validate_optical_data

DirectionType = Literal["iso", "x", "y", "z"]
_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}
_FOUR_PI_E_OVER_HC = (4.0 * np.pi * constants.e) / (constants.h * constants.c)


@dataclass
class OpticalData:
    """Container for DFT frequency-dependent complex dielectric tensor data.

    Attributes
    ----------
    energy : np.ndarray
        Photon energy grid in eV, shape ``(N,)``.
    eps_real : np.ndarray
        Real part of the dielectric tensor along (xx, yy, zz), shape ``(N, 3)``.
    eps_imag : np.ndarray
        Imaginary part of the dielectric tensor along (xx, yy, zz), shape ``(N, 3)``.
    eg : float
        Fundamental (electronic) band gap in eV.
    eg_da : float
        Direct-allowed optical band gap in eV.
    """

    energy: np.ndarray
    eps_real: np.ndarray
    eps_imag: np.ndarray
    eg: float
    eg_da: float


@dataclass
class OpticalProperties:
    """Derived linear optical properties along a selected crystallographic direction."""

    energy: np.ndarray
    eps_real: np.ndarray
    eps_imag: np.ndarray
    n: np.ndarray
    k: np.ndarray
    alpha_m: np.ndarray
    alpha_cm: np.ndarray
    reflectivity: np.ndarray
    eg: float
    eg_da: float
    direction: str
    scissor_ev: float


def select_dielectric_components(
    data: OpticalData,
    direction: DirectionType = "iso",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract directional or isotropic-averaged ``(eps_real, eps_imag)`` arrays."""
    dir_key = direction.lower()
    if dir_key == "iso":
        eps_r = np.mean(data.eps_real, axis=1)
        eps_i = np.mean(data.eps_imag, axis=1)
    elif dir_key in _AXIS_INDEX:
        idx = _AXIS_INDEX[dir_key]
        eps_r = data.eps_real[:, idx]
        eps_i = data.eps_imag[:, idx]
    else:
        raise ValueError(
            f"Invalid direction '{direction}'. Expected one of 'iso', 'x', 'y', 'z'."
        )
    return eps_r, eps_i


def compute_optical_constants(
    energy_ev: np.ndarray,
    eps_real: np.ndarray,
    eps_imag: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(n, k, alpha_m, alpha_cm, reflectivity)`` from dielectric arrays.

    Uses exact SI physical constants from ``scipy.constants``:
    - ``n = sqrt((|eps| + eps_1) / 2)``
    - ``k = sqrt((|eps| - eps_1) / 2)``
    - ``R = ((n - 1)^2 + k^2) / ((n + 1)^2 + k^2)``
    - ``alpha_m = (4 * pi * E_eV * e / (h * c)) * k``
    """
    e_ev = np.asarray(energy_ev, dtype=np.float64)
    er = np.asarray(eps_real, dtype=np.float64)
    ei = np.maximum(np.asarray(eps_imag, dtype=np.float64), 0.0)

    eps_mag = np.hypot(er, ei)
    n = np.sqrt(np.maximum(0.5 * (eps_mag + er), 0.0))
    k = np.sqrt(np.maximum(0.5 * (eps_mag - er), 0.0))

    denom = (n + 1.0) ** 2 + k ** 2
    reflectivity = np.where(denom > 0.0, ((n - 1.0) ** 2 + k ** 2) / denom, 0.0)

    alpha_m = np.maximum(_FOUR_PI_E_OVER_HC * np.maximum(e_ev, 0.0) * k, 0.0)
    alpha_cm = alpha_m * 1.0e-2
    return n, k, alpha_m, alpha_cm, reflectivity


def compute_optical_properties(
    data: OpticalData,
    direction: DirectionType = "iso",
    scissor_ev: float = 0.0,
    shift_gaps: bool = True,
) -> OpticalProperties:
    """Validate optical data, apply direction & scissor shift, and compute optical constants.

    Parameters
    ----------
    data : OpticalData
        Raw dielectric data container.
    direction : {'iso', 'x', 'y', 'z'}, default 'iso'
        Crystallographic direction or isotropic trace average.
    scissor_ev : float, default 0.0
        Rigid energy scissor shift in eV (positive or negative).
    shift_gaps : bool, default True
        Whether to shift ``eg`` and ``eg_da`` by ``scissor_ev`` along with the
        spectrum grid. Set ``False`` when ``eg`` / ``eg_da`` already represent
        target gaps and only the spectral energy axis should be shifted.
    """
    clean = validate_optical_data(data)
    eps_r, eps_i = select_dielectric_components(clean, direction=direction)

    scissor = float(scissor_ev)
    energy = clean.energy + scissor
    if scissor < 0.0:
        pos_mask = energy >= 0.0
        if np.sum(pos_mask) < 2:
            raise ValueError(
                f"Scissor shift of {scissor} eV leaves fewer than 2 non-negative energy points."
            )
        energy = energy[pos_mask]
        eps_r = eps_r[pos_mask]
        eps_i = eps_i[pos_mask]

    eg = max(0.0, clean.eg + scissor) if shift_gaps else clean.eg
    eg_da = max(eg, clean.eg_da + scissor) if shift_gaps else clean.eg_da

    n, k, alpha_m, alpha_cm, reflectivity = compute_optical_constants(
        energy, eps_r, eps_i
    )
    return OpticalProperties(
        energy=energy,
        eps_real=eps_r,
        eps_imag=eps_i,
        n=n,
        k=k,
        alpha_m=alpha_m,
        alpha_cm=alpha_cm,
        reflectivity=reflectivity,
        eg=eg,
        eg_da=eg_da,
        direction=direction.lower(),
        scissor_ev=scissor,
    )
