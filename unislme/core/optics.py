"""Optical constants and scissor operators (rigid and differential Kramers-Kronig)."""
from __future__ import annotations

import numpy as np
from scipy import constants as C

HBAR_C_EV_CM = C.hbar * C.c / C.e * 100.0  # eV * cm


def optical_constants(energy_ev, eps_real, eps_imag) -> dict:
    """n, k, absorption coefficient alpha [cm^-1] and normal-incidence R."""
    E = np.asarray(energy_ev, float)
    e1 = np.asarray(eps_real, float)
    e2 = np.asarray(eps_imag, float)
    mod = np.hypot(e1, e2)
    n = np.sqrt(np.maximum((mod + e1) / 2.0, 0.0))
    k = np.sqrt(np.maximum((mod - e1) / 2.0, 0.0))
    alpha = 2.0 * E * k / HBAR_C_EV_CM
    R = ((n - 1.0) ** 2 + k ** 2) / ((n + 1.0) ** 2 + k ** 2)
    return {"energy_ev": E, "n": n, "k": k, "alpha_cm": alpha, "R": R}


def kk_real_from_imag(energy_ev, eps_imag) -> np.ndarray:
    """(2/pi) P.V. int_0^{E_max} E' eps_imag(E') / (E'^2 - E^2) dE' on the same grid.

    Singularity-subtracted quadrature: the regular part is integrated with the
    trapezoidal rule (diagonal = analytic limit) and the singular part
    E g(E) P.V. int dE'/(E'^2-E^2) = g(E)/2 ln|(E_max-E)/(E_max+E)| analytically.
    """
    E = np.asarray(energy_ev, float)
    g = np.asarray(eps_imag, float)
    if E[0] > 0:
        x = np.concatenate([[0.0], E])
        gx = np.concatenate([[g[0]], g])
        off = 1
    else:
        x, gx, off = E, g, 0
    xg = x * gx
    dxg = np.gradient(xg, x)
    Ei = E[:, None]
    num = xg[None, :] - (E * g)[:, None]
    den = x[None, :] ** 2 - Ei ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        F = num / den
    idx = np.arange(E.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        F[idx, idx + off] = np.where(E > 0, dxg[idx + off] / (2.0 * E), 0.0)
    F[~np.isfinite(F)] = 0.0
    reg = np.trapezoid(F, x, axis=1)
    emax = x[-1]
    half = 0.5 * np.min(np.diff(x))
    with np.errstate(divide="ignore", invalid="ignore"):
        sing = 0.5 * g * np.log(np.maximum(np.abs(emax - E), half) / (emax + E))
    return (2.0 / np.pi) * (reg + sing)


def apply_scissor(energy_ev, eps_real, eps_imag, scissor_ev: float, eg_old_ev: float,
                  mode: str = "kk", rescale_matrix_elements: bool = True) -> dict:
    """Scissor-shift a WIEN2k dielectric function.

    ``mode="kk"``   Differential Kramers-Kronig (Delta-KK):
        eps2_new(E) = eps2(E - D) * ((E - D)/E)^2  [if rescale], 0 below Eg_new
        eps1_new(E) = eps1(E) + (2/pi) P.V. int E'(eps2_new - eps2)/(E'^2 - E^2) dE'
        which keeps WIEN2k's high-energy background (finite EMAX) intact.
    ``mode="rigid"`` rigid translation of both eps1 and eps2 by D.
    """
    E = np.asarray(energy_ev, float)
    e1 = np.asarray(eps_real, float)
    e2 = np.asarray(eps_imag, float)
    D = float(scissor_ev)
    eg_new = float(eg_old_ev) + D
    info = {"mode": mode, "scissor_ev": D, "eg_old_ev": float(eg_old_ev), "eg_new_ev": eg_new,
            "rescale_matrix_elements": bool(rescale_matrix_elements and mode == "kk")}
    if D == 0.0:
        return {**info, "eps_real": e1.copy(), "eps_imag": e2.copy(), "delta_eps_real": np.zeros_like(e1)}
    Eold = E - D
    if mode == "rigid":
        e1n = np.interp(Eold, E, e1, left=e1[0], right=e1[-1])
        e2n = np.interp(Eold, E, e2, left=0.0, right=0.0)
        return {**info, "eps_real": e1n, "eps_imag": e2n, "delta_eps_real": e1n - e1}
    if mode != "kk":
        raise ValueError("scissor_mode must be 'kk' or 'rigid'")
    e2n = np.interp(Eold, E, e2, left=0.0, right=0.0)
    if rescale_matrix_elements:
        fac = np.where(Eold > 0, (np.clip(Eold, 0, None) / E) ** 2, 0.0)
        e2n = e2n * fac
    e2n[E < eg_new] = 0.0
    de1 = kk_real_from_imag(E, e2n - e2)
    return {**info, "eps_real": e1 + de1, "eps_imag": e2n, "delta_eps_real": de1}
