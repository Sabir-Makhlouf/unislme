"""Comprehensive physics, numerical, and WIEN2k integration tests for unislme v0.2.0."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import constants as C

import unislme
from unislme.core.optics import apply_scissor, kk_real_from_imag, optical_constants
from unislme.core.slme import (
    blackbody_photon_flux,
    calculate_slme,
    load_spectrum,
    sq_limit_analytic,
    sq_limit_numeric,
)
from unislme.core.validator import validate_optical_data
from unislme.parsers.wien2k import discover_wien2k_files, load_wien2k_folder, parse_epsilon

ROOT = Path(__file__).resolve().parents[1]
WIEN2K_DIR = ROOT / "wien2k_inputs"


def test_version():
    assert unislme.__version__ == "0.2.0"


def test_exact_optical_constants_3_plus_4i():
    """For eps = 3 + 4i, n = 2 and k = 1 exactly."""
    E = np.array([2.0])
    oc = optical_constants(E, np.array([3.0]), np.array([4.0]))
    assert np.isclose(oc["n"][0], 2.0, rtol=1e-12)
    assert np.isclose(oc["k"][0], 1.0, rtol=1e-12)
    expected_alpha = 2.0 * 2.0 * 1.0 / (C.hbar * C.c / C.e * 100.0)
    assert np.isclose(oc["alpha_cm"][0], expected_alpha, rtol=1e-12)
    expected_R = ((2.0 - 1.0) ** 2 + 1.0 ** 2) / ((2.0 + 1.0) ** 2 + 1.0 ** 2)
    assert np.isclose(oc["R"][0], expected_R, rtol=1e-12)


def test_official_reference_spectra_irradiance():
    am15g = load_spectrum("am15g")
    am0 = load_spectrum("am0")
    assert 999.0 <= am15g.power_w_m2 <= 1002.0
    assert np.isclose(am15g.power_w_m2, 1000.37, atol=0.5)
    assert 1360.0 <= am0.power_w_m2 <= 1367.0
    assert "ASTM G173" in am15g.label
    assert "ASTM E490" in am0.label


def test_hemispherical_blackbody_flux_and_no_double_pi():
    """Verify Phi_bb matches Stefan-Boltzmann hemispherical photon flux integral (NO extra pi)."""
    T = 300.0
    E_ev = np.linspace(1e-4, 5.0, 40000)
    E_j = E_ev * C.e
    phi = blackbody_photon_flux(E_ev, T)
    # Power emitted by ideal blackbody hemisphere = int E * Phi_bb(E, T) dE == sigma * T^4
    power_flux = np.trapezoid(E_j * phi, E_j)
    stefan_boltzmann = C.sigma * T ** 4
    assert np.isclose(power_flux, stefan_boltzmann, rtol=1e-3)


def test_sq_limit_numeric_matches_analytic():
    num = sq_limit_numeric(1.34, 300.0, "am15g")
    ana = sq_limit_analytic(1.34, 300.0, "am15g")
    assert 33.1 <= num["eta"] <= 33.8
    assert abs(num["eta"] - ana["eta"]) < 0.02
    assert abs(num["jsc_ma_cm2"] - ana["jsc_ma_cm2"]) < 0.05
    assert abs(num["voc_v"] - ana["voc_v"]) < 0.002


def test_single_pass_rear_emission_doubles_j0r():
    E = np.linspace(0.5, 5.0, 451)
    alpha = np.where(E >= 1.5, 1e4, 0.0)
    # Optically thick limit so a_ideal ≈ a_single_pass ≈ 1 for E >= 1.5 eV
    r_ideal = calculate_slme(E, alpha, thickness_um=100.0, temperature_k=300.0, eg_ev=1.5, back_reflector="ideal")
    r_sp = calculate_slme(E, alpha, thickness_um=100.0, temperature_k=300.0, eg_ev=1.5, back_reflector="single_pass")
    assert r_ideal.rear_emission_factor == 1.0
    assert r_sp.rear_emission_factor == 2.0
    assert r_ideal.path_factor == 2.0
    assert r_sp.path_factor == 1.0
    assert np.isclose(r_sp.j0_rad_ma_cm2 / r_ideal.j0_rad_ma_cm2, 2.0, rtol=1e-4)
    assert r_sp.efficiency_percent < r_ideal.efficiency_percent


def test_jph_distinct_from_jsc_under_rs_and_rsh():
    E = np.linspace(0.5, 5.0, 451)
    alpha = np.where(E >= 1.4, 5e4, 0.0)
    r_ideal = calculate_slme(E, alpha, 1.0, 300.0, 1.4)
    r_loss = calculate_slme(E, alpha, 1.0, 300.0, 1.4, rs_ohm_cm2=5.0, rsh_ohm_cm2=50.0, n_id=1.2)
    assert np.isclose(r_loss.jph_ma_cm2, r_ideal.jph_ma_cm2, rtol=1e-12)
    assert r_loss.jsc_ma_cm2 < r_loss.jph_ma_cm2
    assert r_loss.efficiency_percent < r_loss.slme_percent
    assert np.isclose(r_loss.slme_percent, r_ideal.slme_percent, rtol=1e-12)
    # Approximate analytical short-circuit relation Jsc ≈ Jph / (1 + Rs/Rsh)
    assert np.isclose(r_loss.jsc_ma_cm2, r_loss.jph_ma_cm2 / (1.0 + 5.0 / 50.0), rtol=1e-3)


def test_si_extreme_fr_diode_ff():
    """Normalized dimensionless voltage optimization must yield exact low-Voc linear FF ≈ 0.25."""
    E = np.linspace(0.5, 5.0, 451)
    alpha = np.where(E >= 1.2, 1e4, 0.0)
    r = calculate_slme(E, alpha, 1.0, 300.0, eg_ev=1.2, eg_da_ev=3.16)
    assert r.fr < 1e-30
    assert np.isclose(r.ff, 0.25, atol=1e-3)


def test_differential_kk_vs_rigid_scissor():
    E = np.linspace(0.05, 15.0, 600)
    e2 = np.where(E > 0.5, 10.0 * np.exp(-((E - 3.5) / 1.2) ** 2), 0.0)
    e1 = 1.0 + kk_real_from_imag(E, e2)
    sc_kk = apply_scissor(E, e1, e2, scissor_ev=1.2, eg_old_ev=0.5, mode="kk", rescale_matrix_elements=True)
    sc_rg = apply_scissor(E, e1, e2, scissor_ev=1.2, eg_old_ev=0.5, mode="rigid")
    # Sub-gap eps2 must be zeroed below Eg_new = 1.7 eV in KK mode
    assert np.all(sc_kk["eps_imag"][E < 1.7] == 0.0)
    # Static dielectric constant drops under KK scissor (Penn model trend), unlike rigid shift
    assert sc_kk["eps_real"][0] < e1[0]
    assert np.isclose(sc_rg["eps_real"][0], e1[0], rtol=1e-12)
    assert not np.allclose(sc_kk["eps_real"], sc_rg["eps_real"])


def test_validator_non_silent_counters():
    E = np.array([2.0, 1.0, 1.0, 3.0, np.nan, 4.0])
    e1 = np.array([5.0, 6.0, 6.0, 4.0, 3.0, 2.0])
    e2 = np.array([0.5, -0.2, 0.1, 1.0, 0.5, 0.3])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Eo, e1o, e2o, rep = validate_optical_data(E, e1, e2, source="synthetic_dirty", warn=True)
    assert rep.modified
    assert rep.n_nonfinite_dropped == 1
    assert rep.was_unsorted is True
    assert rep.n_duplicates_dropped == 1
    assert rep.n_negative_eps2_clipped == 1
    assert np.all(np.diff(Eo) > 0)
    assert np.all(e2o >= 0.0)
    assert len(caught) >= 4


def test_wien2k_drude_detection():
    folder = WIEN2K_DIR / "Metallic_Drude"
    files = discover_wien2k_files(folder)
    assert files["epsilon"] is not None
    calc = load_wien2k_folder(folder)
    e1, e2 = calc.epsilon.isotropic()
    _, _, _, rep = validate_optical_data(calc.epsilon.energy, e1, e2, calc.epsilon.header,
                                         source=str(files["epsilon"]), warn=False)
    assert rep.header_intraband is True
    assert rep.eps1_lowE < 0
    assert rep.is_metallic_or_drude is True


def test_wien2k_dynamic_parsing_1_2_3_components(tmp_path: Path):
    # Real 1-component (cubic) GaAs_mBJ
    gaas = load_wien2k_folder(WIEN2K_DIR / "GaAs_mBJ")
    assert gaas.epsilon.n_components == 1
    assert set(gaas.epsilon.tensor().keys()) == {"xx", "yy", "zz"}
    assert np.allclose(gaas.epsilon.tensor()["xx"][0], gaas.epsilon.tensor()["zz"][0])

    # Real 2-component (tetragonal) CuInSe2_mBJ
    cis = load_wien2k_folder(WIEN2K_DIR / "CuInSe2_mBJ")
    assert cis.epsilon.n_components == 2
    t = cis.epsilon.tensor()
    assert np.allclose(t["xx"][0], t["yy"][0])
    assert not np.allclose(t["xx"][0], t["zz"][0])

    # Synthetic 3-component (orthorhombic) run.epsilon
    ortho = tmp_path / "run.epsilon"
    ortho.write_text(
        "# Lorentzian broadening with gamma= 0.100000  [eV]\n"
        "# Im(epsilon) shifted by   0.0000   [eV]\n"
        "# No intraband contributions added\n"
        "# Energy [eV] Re_eps_xx Im_eps_xx Re_eps_yy Im_eps_yy Re_eps_zz Im_eps_zz\n"
        "  0.5  4.0  0.1  5.0  0.2  6.0  0.3\n"
        "  1.0  4.2  0.5  5.2  0.6  6.2  0.7\n"
        "  1.5  4.4  1.0  5.4  1.1  6.4  1.2\n"
    )
    ep = parse_epsilon(ortho)
    assert ep.n_components == 3
    assert ep.components_in_file == ["xx", "yy", "zz"]
    iso1, iso2 = ep.isotropic()
    assert np.allclose(iso1, [5.0, 5.2, 5.4])
    assert np.allclose(iso2, [0.2, 0.6, 1.1])
