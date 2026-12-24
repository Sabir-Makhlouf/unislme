"""Transparent, non-silent validation of dielectric data + Drude/metal detector.

Every modification (sorting, NaN/Inf removal, duplicate removal, clipping of
negative eps_imag) is counted in a :class:`ValidationReport` and announced via
``warnings.warn`` -- nothing is changed silently.

Metal / Drude detector (calibrated on WIEN2k Al with intraband terms and on
synthetic weak metals, narrow-gap and heavily-smeared semiconductors):

1. header flag   : ``Intraband contributions added: w_p=...`` in ``*.epsilon``
2. eps1 < 0      : negative real part at the lowest tabulated energy
3. eps2 diverges : eps2(E_min) > ``eps2_abs_threshold`` AND
                   eps2(E_min) / eps2(E_ref) > ``divergence_ratio_threshold``
                   (Drude eps2 ~ w_p^2 gamma / E^3, interband eps2 -> const/0)
"""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class ValidationReport:
    source: str = ""
    n_points_raw: int = 0
    n_points_final: int = 0
    n_nonfinite_dropped: int = 0
    n_duplicates_dropped: int = 0
    was_unsorted: bool = False
    n_negative_eps2_clipped: int = 0
    min_negative_eps2: float = 0.0
    energy_min_ev: float = float("nan")
    energy_max_ev: float = float("nan")
    de_mean_ev: float = float("nan")
    de_min_ev: float = float("nan")
    de_max_ev: float = float("nan")
    uniform_grid: bool = False
    energy_unit: str | None = None
    unit_ok: bool = True
    header_intraband: bool = False
    header_wp_ev: float | None = None
    header_gamma_ev: float | None = None
    eps1_lowE: float = float("nan")
    eps2_lowE: float = float("nan")
    eps2_ref: float = float("nan")
    eps2_divergence_ratio: float = float("nan")
    is_metallic_or_drude: bool = False
    metallic_reasons: list = field(default_factory=list)
    messages: list = field(default_factory=list)

    @property
    def modified(self) -> bool:
        return bool(self.n_nonfinite_dropped or self.n_duplicates_dropped or self.was_unsorted
                    or self.n_negative_eps2_clipped)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["modified"] = self.modified
        return d

    def summary(self) -> str:
        return (f"N={self.n_points_final}/{self.n_points_raw}; nonfinite={self.n_nonfinite_dropped}; "
                f"dup={self.n_duplicates_dropped}; unsorted={self.was_unsorted}; "
                f"neg_eps2_clipped={self.n_negative_eps2_clipped}; "
                f"E=[{self.energy_min_ev:.4f},{self.energy_max_ev:.3f}] eV; dE={self.de_mean_ev:.5f} eV; "
                f"metal={self.is_metallic_or_drude}")


def validate_optical_data(energy, eps_real, eps_imag, header: dict | None = None, source: str = "",
                          eps2_abs_threshold: float = 10.0, divergence_ratio_threshold: float = 10.0,
                          e_ref_ev: float = 0.5, warn: bool = True):
    """Validate and (transparently) clean dielectric data.

    ``eps_real`` / ``eps_imag`` may be 1-D (N,) or 2-D (N, ncomp).
    Returns ``(energy, eps_real, eps_imag, report)``.
    """
    E = np.asarray(energy, dtype=float).copy()
    e1 = np.asarray(eps_real, dtype=float).copy()
    e2 = np.asarray(eps_imag, dtype=float).copy()
    one_d = e1.ndim == 1
    if one_d:
        e1, e2 = e1[:, None], e2[:, None]
    rep = ValidationReport(source=str(source), n_points_raw=int(E.size))
    header = header or {}
    rep.energy_unit = header.get("energy_unit")
    rep.header_intraband = bool(header.get("intraband_added", False))
    rep.header_wp_ev = header.get("wp_ev")
    rep.header_gamma_ev = header.get("gamma_ev")

    def note(msg):
        rep.messages.append(msg)
        if warn:
            warnings.warn(f"[{source}] {msg}", stacklevel=3)

    good = np.isfinite(E) & np.all(np.isfinite(e1), axis=1) & np.all(np.isfinite(e2), axis=1)
    rep.n_nonfinite_dropped = int((~good).sum())
    if rep.n_nonfinite_dropped:
        note(f"dropped {rep.n_nonfinite_dropped} rows containing NaN/Inf")
    E, e1, e2 = E[good], e1[good], e2[good]
    if E.size > 1 and np.any(np.diff(E) < 0):
        rep.was_unsorted = True
        note("energy grid was unsorted -> rows sorted by energy")
        o = np.argsort(E, kind="mergesort")
        E, e1, e2 = E[o], e1[o], e2[o]
    if E.size > 1:
        keep = np.concatenate([[True], np.diff(E) > 0])
        rep.n_duplicates_dropped = int((~keep).sum())
        if rep.n_duplicates_dropped:
            note(f"dropped {rep.n_duplicates_dropped} duplicate energies")
        E, e1, e2 = E[keep], e1[keep], e2[keep]
    neg = e2 < 0
    rep.n_negative_eps2_clipped = int(neg.sum())
    if rep.n_negative_eps2_clipped:
        rep.min_negative_eps2 = float(e2[neg].min())
        note(f"clipped {rep.n_negative_eps2_clipped} negative eps_imag values (min {rep.min_negative_eps2:.3e}) to 0")
        e2 = np.where(neg, 0.0, e2)
    rep.n_points_final = int(E.size)
    if E.size < 3:
        raise ValueError(f"[{source}] fewer than 3 valid points after validation")
    dE = np.diff(E)
    rep.energy_min_ev, rep.energy_max_ev = float(E[0]), float(E[-1])
    rep.de_mean_ev, rep.de_min_ev, rep.de_max_ev = float(dE.mean()), float(dE.min()), float(dE.max())
    rep.uniform_grid = bool(dE.max() - dE.min() < 0.01 * dE.mean() + 1e-6)
    unit = (rep.energy_unit or "eV").strip().lower()
    rep.unit_ok = unit == "ev" and 0.5 < rep.energy_max_ev < 500.0
    if not rep.unit_ok:
        note(f"energy unit check failed (unit='{rep.energy_unit}', E_max={rep.energy_max_ev:g}); expected eV")

    e1m, e2m = e1.mean(axis=1), e2.mean(axis=1)
    rep.eps1_lowE, rep.eps2_lowE = float(e1m[0]), float(e2m[0])
    rep.eps2_ref = float(np.interp(e_ref_ev, E, e2m))
    rep.eps2_divergence_ratio = float(rep.eps2_lowE / max(rep.eps2_ref, 1e-12))
    if rep.header_intraband:
        rep.metallic_reasons.append(f"header: intraband (Drude) terms added, w_p={rep.header_wp_ev}")
    if rep.eps1_lowE < 0:
        rep.metallic_reasons.append(f"eps1(E_min)={rep.eps1_lowE:.3g} < 0")
    if rep.eps2_lowE > eps2_abs_threshold and rep.eps2_divergence_ratio > divergence_ratio_threshold:
        rep.metallic_reasons.append(
            f"eps2 diverges at low E (eps2(E_min)={rep.eps2_lowE:.3g}, ratio={rep.eps2_divergence_ratio:.3g})")
    rep.is_metallic_or_drude = bool(rep.metallic_reasons)
    if rep.is_metallic_or_drude:
        note("metallic/Drude response detected: " + "; ".join(rep.metallic_reasons))
    if one_d:
        e1, e2 = e1[:, 0], e2[:, 0]
    return E, e1, e2, rep
