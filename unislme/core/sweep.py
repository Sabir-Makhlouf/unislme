"""2D design-space sweep engine (thickness x temperature or any two SLME kwargs)."""
from __future__ import annotations

import numpy as np

from .slme import calculate_slme


def sweep_2d(energy_ev, alpha_cm, thicknesses_um, temperatures_k, eg_ev=None, eg_da_ev=None,
             quantity: str = "slme_percent", **kwargs) -> np.ndarray:
    """Return array [len(temperatures), len(thicknesses)] of ``quantity``.

    The optics (Eg, eps(E)) are held fixed (e.g. 0 K DFT optics); only the
    detailed-balance temperature (black body, Yu-Zunger f_r) changes.
    """
    out = np.empty((len(temperatures_k), len(thicknesses_um)))
    for i, T in enumerate(temperatures_k):
        for j, L in enumerate(thicknesses_um):
            r = calculate_slme(energy_ev, alpha_cm, L, T, eg_ev, eg_da_ev, n_jv=2, **kwargs)
            out[i, j] = getattr(r, quantity)
    return out


def sweep_thickness(energy_ev, alpha_cm, thicknesses_um, temperature_k=300.0, eg_ev=None, eg_da_ev=None,
                    quantity: str = "slme_percent", **kwargs) -> np.ndarray:
    return sweep_2d(energy_ev, alpha_cm, thicknesses_um, [temperature_k], eg_ev, eg_da_ev, quantity, **kwargs)[0]
