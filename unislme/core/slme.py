"""Strict detailed-balance SLME and extended single-diode solver (SI units).

Photon fluxes are per unit photon energy in Joules: [m^-2 s^-1 J^-1].

* Hemispherical black-body photon flux
      Phi_bb(E,T) = 2 pi E^2 / (h^3 c^2 [exp(E/kT) - 1])
* Radiative saturation current (no extra pi):
      J0_r = e * rear_emission_factor * int a(E) Phi_bb(E,T) dE
* Total saturation current  J0 = J0_r / f_r  (f_r = ERE; Yu-Zunger
      f_r = exp(-(Eg_da - Eg)/kT) or user ``fr_override``)
* Extended diode
      J(V) = J_ph - J0 [exp(e(V + J Rs)/(n kT)) - 1] - (V + J Rs)/Rsh
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from importlib import resources

import numpy as np
from scipy import constants as C
from scipy.optimize import brentq, minimize_scalar
from scipy.special import lambertw

h, c, kB, q = C.h, C.c, C.k, C.e
DEFAULT_GRID_EV = np.round(np.arange(0.005, 10.0 + 1e-12, 0.0005), 6)

SPECTRA = {
    "am15g": ("am15g.csv", "ASTM G173-03 AM1.5G (global tilt)"),
    "am0": ("am0.csv", "ASTM E490-00a AM0"),
}


@dataclass(frozen=True)
class Spectrum:
    key: str
    label: str
    wavelength_nm: np.ndarray
    irradiance_w_m2_nm: np.ndarray
    energy_ev: np.ndarray          # ascending
    flux_per_j: np.ndarray         # m^-2 s^-1 J^-1, ascending energy
    power_w_m2: float


def _norm_key(name: str) -> str:
    k = name.lower().replace(".", "").replace("_", "").replace("-", "").replace(" ", "")
    return {"am15": "am15g", "g173": "am15g", "astmg173": "am15g", "e490": "am0", "astme490": "am0"}.get(k, k)


@lru_cache(maxsize=None)
def load_spectrum(name: str = "am15g") -> Spectrum:
    key = _norm_key(name)
    if key not in SPECTRA:
        raise ValueError(f"unknown spectrum '{name}' (use 'am15g' or 'am0')")
    fname, label = SPECTRA[key]
    rows = []
    with resources.files("unislme").joinpath("data", fname).open("r") as f:
        for ln in f:
            s = ln.strip()
            if not s or s.startswith("#") or not (s[0].isdigit() or s[0] == "."):
                continue
            a, b = s.split(",")[:2]
            rows.append((float(a), float(b)))
    arr = np.array(rows)
    wl, irr = arr[:, 0], arr[:, 1]
    power = float(np.trapezoid(irr, wl))
    lam = wl * 1e-9
    flux = (irr * 1e9) * lam ** 3 / (h * c) ** 2   # Phi_E = I_lambda lambda^3/(hc)^2
    E = h * c / lam / q
    o = np.argsort(E)
    return Spectrum(key, label, wl, irr, E[o], flux[o], power)


def solar_flux_on_grid(grid_ev, spectrum: str = "am15g") -> np.ndarray:
    s = load_spectrum(spectrum)
    return np.interp(grid_ev, s.energy_ev, s.flux_per_j, left=0.0, right=0.0)


def blackbody_photon_flux(energy_ev, temperature_k: float) -> np.ndarray:
    """Hemispherical black-body photon flux [m^-2 s^-1 J^-1]."""
    EJ = np.asarray(energy_ev, float) * q
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        out = 2.0 * np.pi * EJ ** 2 / (h ** 3 * c ** 2 * np.expm1(EJ / (kB * temperature_k)))
    return np.nan_to_num(out, nan=0.0, posinf=0.0)


def yu_zunger_fr(eg_ev: float | None, eg_da_ev: float | None, temperature_k: float) -> float:
    if eg_ev is None or eg_da_ev is None:
        return 1.0
    d = max(float(eg_da_ev) - float(eg_ev), 0.0)
    return float(np.exp(-d * q / (kB * temperature_k)))


# --------------------------------------------------------------------------
# diode solver
# --------------------------------------------------------------------------
def _solve_diode(jph, j0, T, n_id=1.0, rs=0.0, rsh=np.inf, n_jv=201):
    """All currents in A/m^2, resistances in Ohm m^2."""
    vt = n_id * kB * T / q
    if jph <= 0:
        return dict(voc=0.0, jsc=0.0, vmp=0.0, jmp=0.0, pmax=0.0, ff=0.0, V=np.zeros(1), J=np.zeros(1))
    ideal_voc = vt * np.log1p(jph / j0)
    shunt = np.isfinite(rsh)

    def j_of_v(V):
        if rs == 0.0:
            return jph - j0 * np.expm1(min(V / vt, 700.0)) - (V / rsh if shunt else 0.0)

        def f(J):
            x = V + J * rs
            return jph - j0 * np.expm1(min(x / vt, 700.0)) - (x / rsh if shunt else 0.0) - J

        hi = jph + 1e-12
        lo = min(-V / rs, 0.0) - abs(jph) - 1.0
        while f(lo) < 0:
            lo *= 2.0
        return brentq(f, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=500)

    if shunt:
        voc = brentq(lambda V: jph - j0 * np.expm1(min(V / vt, 700.0)) - V / rsh, 0.0, ideal_voc,
                     xtol=1e-13) if ideal_voc > 0 else 0.0
    else:
        voc = ideal_voc
    jsc = j_of_v(0.0)
    if voc > 0:
        res = minimize_scalar(lambda u: -u * j_of_v(u * voc), bounds=(0.0, 1.0), method="bounded",
                              options={"xatol": 1e-10})
        vmp = float(res.x * voc)
    else:
        vmp = 0.0
    jmp = float(j_of_v(vmp))
    pmax = vmp * jmp
    V = np.linspace(0.0, voc, n_jv)
    J = np.array([j_of_v(v) for v in V])
    ff = pmax / (voc * jsc) if voc > 0 and jsc > 0 else 0.0
    return dict(voc=float(voc), jsc=float(jsc), vmp=vmp, jmp=jmp, pmax=float(pmax), ff=float(ff), V=V, J=J)


# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------
@dataclass
class SLMEResult:
    slme_percent: float
    efficiency_percent: float
    jph_ma_cm2: float
    jsc_ma_cm2: float
    voc_v: float
    ff: float
    vmp_v: float
    jmp_ma_cm2: float
    pmax_w_m2: float
    j0_rad_ma_cm2: float
    j0_ma_cm2: float
    fr: float
    pin_w_m2: float
    thickness_um: float
    temperature_k: float
    spectrum: str
    back_reflector: str
    path_factor: float
    rear_emission_factor: float
    subgap_cutoff: bool
    rs_ohm_cm2: float
    rsh_ohm_cm2: float
    n_id: float
    front_reflectivity: bool
    ideal: dict = field(default_factory=dict)
    v_curve: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    j_curve_ma_cm2: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)

    def to_dict(self, include_curves: bool = False) -> dict:
        d = asdict(self)
        if include_curves:
            d["v_curve"] = self.v_curve.tolist()
            d["j_curve_ma_cm2"] = self.j_curve_ma_cm2.tolist()
        else:
            d.pop("v_curve")
            d.pop("j_curve_ma_cm2")
        d["ideal"] = {k: v for k, v in self.ideal.items() if k not in ("V", "J")}
        return d


def efficiency_from_absorptivity(grid_ev, a_abs, a_emit, temperature_k=300.0, *, spectrum="am15g",
                                 fr=1.0, rear_emission_factor=1.0, rs_ohm_cm2=0.0,
                                 rsh_ohm_cm2=np.inf, n_id=1.0, n_jv=201) -> dict:
    """Detailed-balance solve from absorptivities (a_abs: sun, a_emit: thermal emission)."""
    if not (0.0 < fr <= 1.0):
        raise ValueError("fr (ERE) must lie in (0, 1]")
    EJ = np.asarray(grid_ev) * q
    phi_sun = solar_flux_on_grid(grid_ev, spectrum)
    phi_bb = blackbody_photon_flux(grid_ev, temperature_k)
    jph = q * np.trapezoid(a_abs * phi_sun, EJ)
    j0r = q * rear_emission_factor * np.trapezoid(a_emit * phi_bb, EJ)
    j0r = max(j0r, 1e-300)
    j0 = j0r / fr
    sol = _solve_diode(jph, j0, temperature_k, n_id, rs_ohm_cm2 * 1e-4, rsh_ohm_cm2 * 1e-4, n_jv)
    pin = load_spectrum(spectrum).power_w_m2
    sol.update(jph=jph, j0r=j0r, j0=j0, pin=pin, eta=100.0 * sol["pmax"] / pin)
    return sol


def _grid_alpha(energy_ev, alpha_cm, grid, eg_ev, subgap_cutoff):
    a = np.interp(grid, energy_ev, alpha_cm, left=0.0, right=0.0)
    if subgap_cutoff:
        if eg_ev is None:
            raise ValueError("subgap_cutoff=True requires eg_ev")
        a = np.where(grid < eg_ev, 0.0, a)
    return a


def calculate_slme(energy_ev, alpha_cm, thickness_um: float, temperature_k: float = 300.0,
                   eg_ev: float | None = None, eg_da_ev: float | None = None, *,
                   spectrum: str = "am15g", fr_override: float | None = None, use_yu_zunger: bool = True,
                   subgap_cutoff: bool = True, back_reflector: str = "ideal",
                   rear_emission_factor: float | None = None, reflectivity=None,
                   rs_ohm_cm2: float = 0.0, rsh_ohm_cm2: float = np.inf, n_id: float = 1.0,
                   grid=None, n_jv: int = 201) -> SLMEResult:
    """SLME (ideal) + extended device efficiency for an absorber of thickness L.

    ``slme_percent``      : ideal SLME (Rs=0, Rsh=inf, n=1, R=0, ideal mirror, same f_r)
    ``efficiency_percent``: device efficiency with the requested non-idealities
    """
    grid = DEFAULT_GRID_EV if grid is None else np.asarray(grid, float)
    if back_reflector not in ("ideal", "single_pass"):
        raise ValueError("back_reflector must be 'ideal' or 'single_pass'")
    if fr_override is not None:
        if not (0.0 < fr_override <= 1.0):
            raise ValueError("fr_override must lie in (0, 1]")
        fr = float(fr_override)
    else:
        fr = yu_zunger_fr(eg_ev, eg_da_ev, temperature_k) if use_yu_zunger else 1.0
    alpha = _grid_alpha(np.asarray(energy_ev, float), np.asarray(alpha_cm, float), grid, eg_ev, subgap_cutoff)
    aL = alpha * thickness_um * 1e-4

    # ideal SLME reference
    a_ideal = -np.expm1(-2.0 * aL)
    ideal = efficiency_from_absorptivity(grid, a_ideal, a_ideal, temperature_k, spectrum=spectrum, fr=fr,
                                         rear_emission_factor=1.0, n_jv=n_jv)
    # device
    path = 2.0 if back_reflector == "ideal" else 1.0
    if rear_emission_factor is None:
        rear_emission_factor = 1.0 if back_reflector == "ideal" else 2.0
    R = 0.0 if reflectivity is None else np.clip(
        np.interp(grid, np.asarray(energy_ev, float), np.asarray(reflectivity, float)), 0.0, 1.0)
    a_dev = (1.0 - R) * -np.expm1(-path * aL)
    ideal_device = (back_reflector == "ideal" and reflectivity is None and rs_ohm_cm2 == 0.0
                    and not np.isfinite(rsh_ohm_cm2) and n_id == 1.0 and rear_emission_factor == 1.0)
    dev = ideal if ideal_device else efficiency_from_absorptivity(
        grid, a_dev, a_dev, temperature_k, spectrum=spectrum, fr=fr,
        rear_emission_factor=rear_emission_factor, rs_ohm_cm2=rs_ohm_cm2, rsh_ohm_cm2=rsh_ohm_cm2,
        n_id=n_id, n_jv=n_jv)
    ideal_summary = {"slme_percent": ideal["eta"], "jph_ma_cm2": ideal["jph"] / 10, "jsc_ma_cm2": ideal["jsc"] / 10,
                     "voc_v": ideal["voc"], "ff": ideal["ff"], "j0_ma_cm2": ideal["j0"] / 10,
                     "V": ideal["V"], "J": ideal["J"] / 10}
    return SLMEResult(
        slme_percent=ideal["eta"], efficiency_percent=dev["eta"], jph_ma_cm2=dev["jph"] / 10,
        jsc_ma_cm2=dev["jsc"] / 10, voc_v=dev["voc"], ff=dev["ff"], vmp_v=dev["vmp"], jmp_ma_cm2=dev["jmp"] / 10,
        pmax_w_m2=dev["pmax"], j0_rad_ma_cm2=dev["j0r"] / 10, j0_ma_cm2=dev["j0"] / 10, fr=fr,
        pin_w_m2=dev["pin"], thickness_um=float(thickness_um), temperature_k=float(temperature_k),
        spectrum=load_spectrum(spectrum).label, back_reflector=back_reflector, path_factor=path,
        rear_emission_factor=float(rear_emission_factor), subgap_cutoff=bool(subgap_cutoff),
        rs_ohm_cm2=float(rs_ohm_cm2), rsh_ohm_cm2=float(rsh_ohm_cm2), n_id=float(n_id),
        front_reflectivity=reflectivity is not None, ideal=ideal_summary,
        v_curve=dev["V"], j_curve_ma_cm2=dev["J"] / 10)


# --------------------------------------------------------------------------
# Shockley-Queisser
# --------------------------------------------------------------------------
def sq_limit_numeric(eg_ev: float, temperature_k: float = 300.0, spectrum: str = "am15g", grid=None) -> dict:
    """SQ limit through the general numerical engine (step absorptivity on the grid)."""
    grid = DEFAULT_GRID_EV if grid is None else grid
    a = (grid >= eg_ev).astype(float)
    s = efficiency_from_absorptivity(grid, a, a, temperature_k, spectrum=spectrum)
    return {"eta": s["eta"], "jsc_ma_cm2": s["jsc"] / 10, "voc_v": s["voc"], "ff": s["ff"], "j0_ma_cm2": s["j0"] / 10}


def sq_limit_analytic(eg_ev: float, temperature_k: float = 300.0, spectrum: str = "am15g", nterms: int = 400) -> dict:
    """Semi-analytical SQ reference.

    J_sc: exact piecewise-linear integration of the native ASTM table up to lambda_g = hc/Eg.
    J_0 : closed-form polylog series of the hemispherical black-body integral.
    P_max: Lambert-W closed form.
    """
    s = load_spectrum(spectrum)
    lam_g = h * c / (eg_ev * q) * 1e9
    wl, irr = s.wavelength_nm, s.irradiance_w_m2_nm
    phi_l = irr * (wl * 1e-9) / (h * c)  # photons m^-2 s^-1 nm^-1
    m = wl < lam_g
    x = np.append(wl[m], lam_g)
    y = np.append(phi_l[m], np.interp(lam_g, wl, phi_l))
    jsc = q * np.trapezoid(y, x)
    kT = kB * temperature_k
    xg = eg_ev * q / kT
    k = np.arange(1, nterms + 1)
    series = np.sum(np.exp(-k * xg) * (xg ** 2 / k + 2 * xg / k ** 2 + 2 / k ** 3))
    j0 = q * 2 * np.pi * kT ** 3 / (h ** 3 * c ** 2) * series
    vt = kT / q
    voc = vt * np.log1p(jsc / j0)
    w = np.real(lambertw(np.e * (1 + jsc / j0)))
    vmp = vt * (w - 1)
    jmp = jsc - j0 * np.expm1(vmp / vt)
    pmax = vmp * jmp
    return {"eta": 100 * pmax / s.power_w_m2, "jsc_ma_cm2": jsc / 10, "voc_v": voc,
            "ff": pmax / (voc * jsc), "j0_ma_cm2": j0 / 10}
