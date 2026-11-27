"""Spectroscopic Limited Maximum Efficiency (SLME) and diode J-V solver."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Literal, Union

import numpy as np
from scipy import constants, optimize

from .optics import DirectionType, OpticalData, OpticalProperties, compute_optical_properties

_TRAPEZOID = getattr(np, "trapezoid", None) or getattr(np, "trapz")

BackReflectorType = Literal["ideal", "single_pass"]
SpectrumType = Union[str, Path]

_AM0_SOLAR_CONSTANT_W_M2 = 1361.0
_AM0_TEMPERATURE_K = 5778.0
_HC_EV_NM = (constants.h * constants.c / constants.e) * 1.0e9
_KB_EV_PER_K = constants.k / constants.e


@dataclass
class SLMEResult:
    """Photovoltaic performance metrics and J-V curve generator for an absorber."""

    slme_percent: float
    jsc_ma_cm2: float
    voc_v: float
    ff_percent: float
    vm_v: float
    jm_ma_cm2: float
    j0_a_m2: float
    fr: float
    p_in_w_m2: float
    thickness_m: float = 1.0e-6
    temperature_k: float = 300.0
    eg: float = 0.0
    eg_da: float = 0.0
    j0_r_a_m2: float = 0.0
    jsc_photo_ma_cm2: float = 0.0
    rs_ohm_cm2: float = 0.0
    rsh_ohm_cm2: float = float("inf")
    back_reflector: str = "ideal"
    include_reflectivity: bool = False
    spectrum: str = "am15g"

    def calculate_jv_curve(
        self,
        n_points: int = 200,
        v_min: float = 0.0,
        v_max: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute ``(voltage_v, current_ma_cm2, power_mw_cm2)`` across ``[v_min, v_max]``.

        Parameters
        ----------
        n_points : int, default 200
            Number of voltage sample points.
        v_min : float, default 0.0
            Minimum voltage in Volts.
        v_max : float or None, default None
            Maximum voltage in Volts; defaults to ``self.voc_v`` (or ``1.0`` if ``voc_v <= 0``).

        Returns
        -------
        tuple of np.ndarray
            ``(voltage_v, current_ma_cm2, power_mw_cm2)``.
        """
        if n_points < 2:
            raise ValueError("n_points must be >= 2.")
        upper_v = self.voc_v if v_max is None else float(v_max)
        if upper_v <= v_min:
            upper_v = v_min + max(self.voc_v, 0.5)
        voltages = np.linspace(float(v_min), upper_v, int(n_points))

        j_photo_a_m2 = self.jsc_photo_ma_cm2 * 10.0
        j0_a_m2 = self.j0_a_m2
        vt = _KB_EV_PER_K * self.temperature_k
        rs_ohm_m2 = self.rs_ohm_cm2 * 1.0e-4
        rsh_ohm_m2 = self.rsh_ohm_cm2 * 1.0e-4

        if j_photo_a_m2 <= 0.0 or j0_a_m2 < 0.0:
            zeros = np.zeros_like(voltages)
            return voltages, zeros, zeros

        j_a_m2 = _solve_diode_current_array(
            voltages=voltages,
            j_photo=j_photo_a_m2,
            j0=j0_a_m2,
            vt=vt,
            rs=rs_ohm_m2,
            rsh=rsh_ohm_m2,
        )
        j_ma_cm2 = j_a_m2 * 0.1
        p_mw_cm2 = voltages * j_ma_cm2
        return voltages, j_ma_cm2, p_mw_cm2


def load_spectrum(spectrum: SpectrumType = "am15g") -> tuple[np.ndarray, np.ndarray, str]:
    """Load solar irradiance spectrum as ``(wavelength_nm, irradiance_W_m2_nm, label)``.

    Supports:
    - ``"am15g"``: bundled official NREL ASTM G173-03 global tilt spectrum.
    - ``"am0"``: analytical 5778 K blackbody scaled to 1361 W/m^2.
    - Path to a custom two-column CSV file (``wavelength_nm,irradiance_W_m2_nm``).
    """
    if isinstance(spectrum, str):
        key = spectrum.strip().lower()
        if key == "am15g":
            csv_path = resources.files("unislme").joinpath("data/am15g.csv")
            with resources.as_file(csv_path) as p:
                wl, irr = _read_spectrum_csv(Path(p))
            return wl, irr, "am15g"
        if key == "am0":
            wl = np.linspace(150.0, 5000.0, 2400)
            wl_m = wl * 1.0e-9
            x = (constants.h * constants.c) / (wl_m * constants.k * _AM0_TEMPERATURE_K)
            inv_expm1 = np.where(
                x > 50.0,
                np.exp(-np.minimum(x, 745.0)),
                1.0 / np.expm1(np.maximum(x, 1e-12)),
            )
            # Planck spectral exitance W/(m^2 m) converted to per-nm via 1e-9
            planck_per_nm = (2.0 * np.pi * constants.h * constants.c**2 / (wl_m**5)) * inv_expm1 * 1.0e-9
            raw_power = float(_TRAPEZOID(planck_per_nm, wl))
            irr = planck_per_nm * (_AM0_SOLAR_CONSTANT_W_M2 / raw_power)
            return wl, irr, "am0"

    path = Path(spectrum)
    if not path.is_file():
        raise FileNotFoundError(
            f"Spectrum '{spectrum}' not recognized ('am15g', 'am0') and file does not exist."
        )
    wl, irr = _read_spectrum_csv(path)
    return wl, irr, str(path)


def _read_spectrum_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read two-column CSV/whitespace spectrum file (wavelength_nm, irradiance_W_m2_nm)."""
    rows: list[tuple[float, float]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.replace(",", " ").split()
            if len(parts) < 2:
                continue
            try:
                wl = float(parts[0])
                irr = float(parts[1])
            except ValueError:
                continue
            if np.isfinite(wl) and np.isfinite(irr) and wl > 0.0:
                rows.append((wl, max(irr, 0.0)))
    if len(rows) < 2:
        raise ValueError(f"Spectrum file '{path}' contains fewer than 2 valid rows.")
    arr = np.asarray(rows, dtype=np.float64)
    order = np.argsort(arr[:, 0])
    arr = arr[order]
    return arr[:, 0], arr[:, 1]


def _blackbody_photon_flux_per_m(wl_m: np.ndarray, temperature_k: float) -> np.ndarray:
    """Overflow-safe planar hemispherical blackbody photon flux [photons / (s * m^2 * m)]."""
    x = (constants.h * constants.c) / (wl_m * constants.k * temperature_k)
    inv_expm1 = np.where(
        x > 50.0,
        np.exp(-np.minimum(x, 745.0)),
        1.0 / np.expm1(np.maximum(x, 1e-12)),
    )
    # 2 * pi * c / lambda^4 / (exp(hc/(lambda*k*T)) - 1)
    return (2.0 * np.pi * constants.c / (wl_m**4)) * inv_expm1


def _solve_diode_current_array(
    voltages: np.ndarray,
    j_photo: float,
    j0: float,
    vt: float,
    rs: float,
    rsh: float,
) -> np.ndarray:
    """Solve single-diode implicit J(V) for an array of terminal voltages (SI A/m^2)."""
    if rs == 0.0 and np.isinf(rsh):
        exp_arg = np.minimum(voltages / vt, 700.0)
        return j_photo - j0 * np.expm1(exp_arg)
    if rs == 0.0:
        exp_arg = np.minimum(voltages / vt, 700.0)
        return j_photo - j0 * np.expm1(exp_arg) - voltages / rsh

    # Use internal junction voltage U = V + J * Rs where V(U) = U - J(U) * Rs.
    u_oc = _find_open_circuit_voltage(j_photo, j0, vt, rsh)
    j_out = np.empty_like(voltages, dtype=np.float64)

    def v_minus_target(u: float, target_v: float) -> float:
        j_u = j_photo - j0 * np.expm1(min(u / vt, 700.0)) - (u / rsh if np.isfinite(rsh) else 0.0)
        return (u - j_u * rs) - target_v

    # Maximum U needed if v_max > u_oc
    max_v = float(np.max(voltages))
    u_upper_bound = max(u_oc, max_v + j_photo * rs) + 1.0
    # Clamp u_upper_bound so exp(u / vt) never explodes when solving beyond Voc
    u_safe_max = min(u_upper_bound, vt * 650.0)

    for idx, v_val in enumerate(voltages):
        lo = min(0.0, float(v_val))
        hi = max(u_oc, float(v_val) + max(j_photo, 0.0) * rs, 0.5)
        hi = min(hi, u_safe_max)
        while v_minus_target(lo, float(v_val)) > 0.0 and lo > -u_safe_max:
            lo -= max(1.0, abs(lo))
        while v_minus_target(hi, float(v_val)) < 0.0 and hi < u_safe_max:
            hi = min(u_safe_max, hi + max(1.0, abs(hi)))
        if v_minus_target(lo, float(v_val)) <= 0.0 <= v_minus_target(hi, float(v_val)):
            u_sol = optimize.brentq(v_minus_target, lo, hi, args=(float(v_val),), xtol=1e-12)
            j_out[idx] = (u_sol - float(v_val)) / rs
        else:
            j_out[idx] = 0.0
    return j_out


def _find_open_circuit_voltage(j_photo: float, j0: float, vt: float, rsh: float) -> float:
    """Find open-circuit voltage Voc (equals internal U_oc at J=0) in Volts."""
    if j_photo <= 0.0:
        return 0.0
    if j0 <= 0.0:
        if np.isfinite(rsh):
            return j_photo * rsh
        return 0.0

    ratio = j_photo / j0
    if np.isinf(rsh):
        return float(vt * np.log1p(ratio))

    # Bracket Voc between 0 and ideal Voc without shunt loss
    u_ideal = float(vt * np.log1p(ratio))
    u_hi = min(u_ideal, j_photo * rsh)
    if u_hi <= 0.0:
        return 0.0

    def f_voc(u: float) -> float:
        return j_photo - j0 * np.expm1(min(u / vt, 700.0)) - u / rsh

    if f_voc(u_hi) >= 0.0:
        return float(u_hi)
    return float(optimize.brentq(f_voc, 0.0, u_hi, xtol=1e-13))


def _solve_mpp(
    j_photo: float,
    j0: float,
    vt: float,
    rs: float,
    rsh: float,
) -> tuple[float, float, float, float, float]:
    """Solve ``(jsc_eff, voc, vm, jm, pmax)`` in SI units (A/m^2, V, W/m^2)."""
    if j_photo <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    voc = _find_open_circuit_voltage(j_photo, j0, vt, rsh)
    if voc <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    inv_rsh = (1.0 / rsh) if np.isfinite(rsh) else 0.0

    def j_of_u(u: float) -> float:
        return j_photo - j0 * np.expm1(min(u / vt, 700.0)) - u * inv_rsh

    if rs == 0.0:
        jsc_eff = j_photo
        res = optimize.minimize_scalar(
            lambda v: -(v * j_of_u(v)),
            bounds=(0.0, voc),
            method="bounded",
            options={"xatol": 1e-12},
        )
        vm = float(res.x)
        jm = float(j_of_u(vm))
        pmax = max(vm * jm, 0.0)
        return jsc_eff, voc, vm, jm, pmax

    # With series resistance Rs > 0, find U_sc where V(U) = U - J(U)*Rs == 0
    def v_of_u(u: float) -> float:
        return u - j_of_u(u) * rs

    if v_of_u(0.0) >= 0.0:
        u_sc = 0.0
    elif v_of_u(voc) <= 0.0:
        u_sc = voc
    else:
        u_sc = float(optimize.brentq(v_of_u, 0.0, voc, xtol=1e-13))

    jsc_eff = max(0.0, float(j_of_u(u_sc)))
    if u_sc >= voc:
        return jsc_eff, voc, 0.0, jsc_eff, 0.0

    res = optimize.minimize_scalar(
        lambda u: -(v_of_u(u) * j_of_u(u)),
        bounds=(u_sc, voc),
        method="bounded",
        options={"xatol": 1e-12},
    )
    u_m = float(res.x)
    vm = max(0.0, float(v_of_u(u_m)))
    jm = max(0.0, float(j_of_u(u_m)))
    pmax = max(vm * jm, 0.0)
    return jsc_eff, voc, vm, jm, pmax


def calculate_slme(
    data: OpticalData | OpticalProperties,
    thickness_m: float = 1.0e-6,
    temperature_k: float = 300.0,
    direction: DirectionType = "iso",
    scissor_ev: float = 0.0,
    shift_gaps: bool = True,
    back_reflector: BackReflectorType = "ideal",
    include_reflectivity: bool = False,
    fr_override: float | None = None,
    rs_ohm_cm2: float = 0.0,
    rsh_ohm_cm2: float = float("inf"),
    spectrum: SpectrumType = "am15g",
    eg_override: float | None = None,
    eg_da_override: float | None = None,
) -> SLMEResult:
    """Calculate the Spectroscopic Limited Maximum Efficiency (Yu & Zunger, 2012).

    Parameters
    ----------
    data : OpticalData or OpticalProperties
        Validated or raw dielectric/optical dataset.
    thickness_m : float, default 1.0e-6
        Absorber thickness in meters.
    temperature_k : float, default 300.0
        Device temperature in Kelvin.
    direction : {'iso', 'x', 'y', 'z'}, default 'iso'
        Crystallographic direction (ignored if ``data`` is already ``OpticalProperties``).
    scissor_ev : float, default 0.0
        Rigid energy shift in eV applied when ``data`` is ``OpticalData``.
    shift_gaps : bool, default True
        Whether ``scissor_ev`` shifts ``eg`` and ``eg_da`` alongside the spectrum.
    back_reflector : {'ideal', 'single_pass'}, default 'ideal'
        Path-length factor: ``2`` for ideal Lambertian/specular back reflector or
        ``1`` for single-pass transmission.
    include_reflectivity : bool, default False
        Include normal-incidence front-surface reflection loss ``(1 - R(E))``.
    fr_override : float or None, default None
        Optional manual radiative recombination fraction (ERE) in ``(0, 1]``.
    rs_ohm_cm2 : float, default 0.0
        Series resistance in ``Ohm*cm^2``.
    rsh_ohm_cm2 : float, default inf
        Shunt resistance in ``Ohm*cm^2``.
    spectrum : {'am15g', 'am0'} or Path/str, default 'am15g'
        Incident solar spectrum identifier or path to custom two-column CSV.
    eg_override : float or None, default None
        Optional override for fundamental gap ``eg`` (eV) after optical preprocessing.
    eg_da_override : float or None, default None
        Optional override for direct-allowed gap ``eg_da`` (eV) after optical preprocessing.
    """
    if thickness_m < 0.0 or not np.isfinite(thickness_m):
        raise ValueError(f"thickness_m must be finite and >= 0, got {thickness_m}.")
    if temperature_k <= 0.0 or not np.isfinite(temperature_k):
        raise ValueError(f"temperature_k must be positive and finite, got {temperature_k}.")
    if rs_ohm_cm2 < 0.0 or not np.isfinite(rs_ohm_cm2):
        raise ValueError(f"rs_ohm_cm2 must be finite and >= 0, got {rs_ohm_cm2}.")
    if rsh_ohm_cm2 <= 0.0 or np.isnan(rsh_ohm_cm2):
        raise ValueError(f"rsh_ohm_cm2 must be > 0 (or inf), got {rsh_ohm_cm2}.")

    br_key = back_reflector.lower()
    if br_key == "ideal":
        pass_factor = 2.0
    elif br_key == "single_pass":
        pass_factor = 1.0
    else:
        raise ValueError(
            f"Invalid back_reflector '{back_reflector}'. Expected 'ideal' or 'single_pass'."
        )

    if isinstance(data, OpticalProperties):
        props = data
    else:
        props = compute_optical_properties(
            data,
            direction=direction,
            scissor_ev=scissor_ev,
            shift_gaps=shift_gaps,
        )

    eg = float(props.eg if eg_override is None else eg_override)
    eg_da = float(props.eg_da if eg_da_override is None else eg_da_override)
    if eg < 0.0 or eg_da < 0.0:
        raise ValueError(f"Band gaps must be >= 0, got eg={eg}, eg_da={eg_da}.")
    if eg_da < eg:
        eg_da = eg

    if fr_override is not None:
        fr = float(fr_override)
        if not (0.0 < fr <= 1.0) or not np.isfinite(fr):
            raise ValueError(f"fr_override must satisfy 0 < fr <= 1, got {fr_override}.")
    else:
        delta_g = max(0.0, eg_da - eg)
        exponent = -delta_g / (_KB_EV_PER_K * temperature_k)
        fr = float(np.exp(max(exponent, -745.0)))

    wl_nm, irr_w_m2_nm, spec_label = load_spectrum(spectrum)
    p_in_w_m2 = float(_TRAPEZOID(irr_w_m2_nm, wl_nm))

    # Build integration wavelength grid including exact band-edge threshold lambda_g
    # so sharp alpha(E < eg) = 0 discontinuities are integrated accurately.
    wl_min, wl_max = float(wl_nm[0]), float(wl_nm[-1])
    if eg > 0.0:
        lambda_g_nm = _HC_EV_NM / eg
        extra_pts: list[float] = []
        if wl_min < lambda_g_nm < wl_max:
            eps_wl = max(1.0e-5 * lambda_g_nm, 1.0e-5)
            if lambda_g_nm - eps_wl > wl_min:
                extra_pts.append(lambda_g_nm - eps_wl)
            extra_pts.append(lambda_g_nm)
            if lambda_g_nm + eps_wl < wl_max:
                extra_pts.append(lambda_g_nm + eps_wl)
        if extra_pts:
            wl_grid_nm = np.unique(np.concatenate([wl_nm, np.asarray(extra_pts)]))
        else:
            wl_grid_nm = wl_nm
    else:
        wl_grid_nm = wl_nm

    irr_grid = np.interp(wl_grid_nm, wl_nm, irr_w_m2_nm)
    wl_grid_m = wl_grid_nm * 1.0e-9
    photon_energy_ev = _HC_EV_NM / wl_grid_nm

    # Interpolate absorption coefficient alpha(E) and reflectivity R(E) onto photon energies
    alpha_interp = np.interp(
        photon_energy_ev,
        props.energy,
        props.alpha_m,
        left=float(props.alpha_m[0]),
        right=float(props.alpha_m[-1]),
    )
    # Zero out sub-bandgap DFT smearing below fundamental gap eg
    if eg > 0.0:
        alpha_interp = np.where(photon_energy_ev >= eg, alpha_interp, 0.0)

    absorptivity = -np.expm1(-pass_factor * np.maximum(alpha_interp, 0.0) * thickness_m)
    if include_reflectivity:
        refl_interp = np.interp(
            photon_energy_ev,
            props.energy,
            props.reflectivity,
            left=float(props.reflectivity[0]),
            right=float(props.reflectivity[-1]),
        )
        absorptivity = absorptivity * np.clip(1.0 - refl_interp, 0.0, 1.0)

    # Solar photon flux per nm: I(W/m^2/nm) * (lambda_m / (h * c))
    solar_flux_per_nm = irr_grid * (wl_grid_m / (constants.h * constants.c))
    jsc_photo_a_m2 = float(constants.e * _TRAPEZOID(solar_flux_per_nm * absorptivity, wl_grid_nm))

    # Radiative recombination dark current J0_r in A/m^2
    # Also handle blackbody emission above max spectrum wavelength if eg is very small
    bb_flux_per_m = _blackbody_photon_flux_per_m(wl_grid_m, temperature_k)
    j0_r_a_m2 = float(constants.e * _TRAPEZOID(bb_flux_per_m * absorptivity, wl_grid_m))

    if eg > 0.0 and (_HC_EV_NM / eg) > wl_max:
        # Extend blackbody emission integration cleanly up to lambda_g
        ext_wl_nm = np.linspace(wl_max, _HC_EV_NM / eg, 500)
        ext_wl_m = ext_wl_nm * 1.0e-9
        ext_e = _HC_EV_NM / ext_wl_nm
        ext_alpha = np.interp(
            ext_e, props.energy, props.alpha_m,
            left=float(props.alpha_m[0]), right=float(props.alpha_m[-1]),
        )
        ext_alpha = np.where(ext_e >= eg, ext_alpha, 0.0)
        ext_abs = -np.expm1(-pass_factor * np.maximum(ext_alpha, 0.0) * thickness_m)
        if include_reflectivity:
            ext_r = np.interp(
                ext_e, props.energy, props.reflectivity,
                left=float(props.reflectivity[0]), right=float(props.reflectivity[-1]),
            )
            ext_abs = ext_abs * np.clip(1.0 - ext_r, 0.0, 1.0)
        ext_bb = _blackbody_photon_flux_per_m(ext_wl_m, temperature_k)
        j0_r_a_m2 += float(constants.e * _TRAPEZOID(ext_bb * ext_abs, ext_wl_m))

    if j0_r_a_m2 > 0.0 and fr > 0.0:
        j0_a_m2 = j0_r_a_m2 / fr
    else:
        j0_a_m2 = 0.0

    vt = _KB_EV_PER_K * temperature_k
    rs_ohm_m2 = rs_ohm_cm2 * 1.0e-4
    rsh_ohm_m2 = rsh_ohm_cm2 * 1.0e-4

    jsc_eff_a_m2, voc_v, vm_v, jm_a_m2, p_max_w_m2 = _solve_mpp(
        j_photo=jsc_photo_a_m2,
        j0=j0_a_m2,
        vt=vt,
        rs=rs_ohm_m2,
        rsh=rsh_ohm_m2,
    )

    slme_percent = 100.0 * (p_max_w_m2 / p_in_w_m2) if p_in_w_m2 > 0.0 else 0.0
    jsc_ma_cm2 = jsc_eff_a_m2 * 0.1
    jm_ma_cm2 = jm_a_m2 * 0.1
    jsc_photo_ma_cm2 = jsc_photo_a_m2 * 0.1
    ff_percent = (
        100.0 * (p_max_w_m2 / (jsc_eff_a_m2 * voc_v))
        if (jsc_eff_a_m2 > 0.0 and voc_v > 0.0)
        else 0.0
    )

    return SLMEResult(
        slme_percent=float(slme_percent),
        jsc_ma_cm2=float(jsc_ma_cm2),
        voc_v=float(voc_v),
        ff_percent=float(ff_percent),
        vm_v=float(vm_v),
        jm_ma_cm2=float(jm_ma_cm2),
        j0_a_m2=float(j0_a_m2),
        fr=float(fr),
        p_in_w_m2=float(p_in_w_m2),
        thickness_m=float(thickness_m),
        temperature_k=float(temperature_k),
        eg=float(eg),
        eg_da=float(eg_da),
        j0_r_a_m2=float(j0_r_a_m2),
        jsc_photo_ma_cm2=float(jsc_photo_ma_cm2),
        rs_ohm_cm2=float(rs_ohm_cm2),
        rsh_ohm_cm2=float(rsh_ohm_cm2),
        back_reflector=br_key,
        include_reflectivity=bool(include_reflectivity),
        spectrum=spec_label,
    )
