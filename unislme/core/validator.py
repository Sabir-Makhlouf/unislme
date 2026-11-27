"""Validation and sanitization utilities for optical dielectric datasets."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .optics import OpticalData

_RY_HA_MAX_ENERGY_THRESHOLD_EV = 3.5


def _normalize_tensor_array(arr: np.ndarray, n_energy: int, name: str) -> np.ndarray:
    """Coerce dielectric tensor input into shape ``(N, 3)`` float64 array."""
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim == 1:
        if out.shape[0] != n_energy:
            raise ValueError(
                f"{name} length ({out.shape[0]}) does not match energy length ({n_energy})."
            )
        out = np.column_stack([out, out, out])
    elif out.ndim == 2:
        if out.shape[0] != n_energy:
            raise ValueError(
                f"{name} row count ({out.shape[0]}) does not match energy length ({n_energy})."
            )
        if out.shape[1] == 1:
            out = np.repeat(out, 3, axis=1)
        elif out.shape[1] != 3:
            raise ValueError(
                f"{name} must have shape (N, 3) or (N, 1), got {out.shape}."
            )
    else:
        raise ValueError(f"{name} must be 1D or 2D, got shape {out.shape}.")
    return out


def validate_optical_data(data: "OpticalData") -> "OpticalData":
    """Validate and sanitize an ``OpticalData`` instance before optical calculations.

    Performs the following checks and cleanups:
    1. Normalizes ``eps_real`` and ``eps_imag`` to ``(N, 3)`` float64 arrays.
    2. Removes any rows containing ``NaN`` or ``Inf`` values (with a warning).
    3. Auto-sorts the energy grid in ascending order if unsorted (with a warning).
    4. Enforces non-negativity ``eps_imag >= 0`` (clipping negatives with a warning).
    5. Emits a clear warning if the energy range suggests Rydberg or Hartree units
       instead of electron-volts (eV).
    """
    from .optics import OpticalData

    energy = np.asarray(data.energy, dtype=np.float64).reshape(-1)
    if energy.size < 2:
        raise ValueError("OpticalData energy grid must contain at least 2 points.")

    eps_real = _normalize_tensor_array(data.eps_real, energy.size, "eps_real")
    eps_imag = _normalize_tensor_array(data.eps_imag, energy.size, "eps_imag")

    finite_mask = (
        np.isfinite(energy)
        & np.all(np.isfinite(eps_real), axis=1)
        & np.all(np.isfinite(eps_imag), axis=1)
    )
    n_invalid = int(np.sum(~finite_mask))
    if n_invalid > 0:
        warnings.warn(
            f"Removed {n_invalid} non-finite (NaN/Inf) entries from optical data.",
            UserWarning,
            stacklevel=2,
        )
        energy = energy[finite_mask]
        eps_real = eps_real[finite_mask]
        eps_imag = eps_imag[finite_mask]

    if energy.size < 2:
        raise ValueError("OpticalData contains fewer than 2 finite data points.")

    if np.any(np.diff(energy) < 0.0):
        warnings.warn(
            "Energy grid was unsorted; automatically sorted in ascending order.",
            UserWarning,
            stacklevel=2,
        )
        order = np.argsort(energy, kind="mergesort")
        energy = energy[order]
        eps_real = eps_real[order]
        eps_imag = eps_imag[order]

    if np.any(eps_imag < 0.0):
        warnings.warn(
            "Negative values found in eps_imag; enforcing eps_imag >= 0 by clipping.",
            UserWarning,
            stacklevel=2,
        )
        eps_imag = np.maximum(eps_imag, 0.0)

    e_max = float(np.max(energy))
    if e_max <= _RY_HA_MAX_ENERGY_THRESHOLD_EV:
        warnings.warn(
            f"Maximum photon energy is {e_max:.4g}, which is unusually low for eV and "
            "suggests Rydberg (Ry) or Hartree (Ha) units instead of eV. Verify energy units.",
            UserWarning,
            stacklevel=2,
        )

    eg = float(data.eg)
    eg_da = float(data.eg_da)
    if not (np.isfinite(eg) and np.isfinite(eg_da)) or eg < 0.0 or eg_da < 0.0:
        raise ValueError(f"Band gaps eg ({eg}) and eg_da ({eg_da}) must be finite and >= 0.")

    if eg_da < eg:
        warnings.warn(
            f"Direct-allowed gap eg_da ({eg_da:.4f} eV) is smaller than fundamental gap "
            f"eg ({eg:.4f} eV); clamping eg_da = eg.",
            UserWarning,
            stacklevel=2,
        )
        eg_da = eg

    return OpticalData(
        energy=energy,
        eps_real=eps_real,
        eps_imag=eps_imag,
        eg=eg,
        eg_da=eg_da,
    )
