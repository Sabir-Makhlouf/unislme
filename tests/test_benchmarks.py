"""Comprehensive unit and benchmark verification tests for UniSLME."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import constants

import unislme
from unislme import (
    PARSER_REGISTRY,
    OpticalData,
    calculate_slme,
    compute_optical_properties,
    load_spectrum,
    parse_generic,
    parse_optical_file,
    parse_qe,
    parse_vasp,
    parse_wien2k,
    register_parser,
    run_2d_sweep,
    validate_optical_data,
)
from unislme.cli import main as cli_main


def _make_step_absorber(
    eg: float = 1.34,
    eg_da: float | None = None,
    eps_real_val: float = 12.0,
    eps_imag_above: float = 25.0,
    e_max: float = 10.0,
    n_pts: int = 800,
) -> OpticalData:
    """Create a synthetic semiconductor dielectric dataset with absorption onset at ``eg``."""
    energy = np.linspace(0.05, e_max, n_pts)
    gap_da = eg if eg_da is None else eg_da
    eps_r = np.full((n_pts, 3), eps_real_val, dtype=np.float64)
    eps_i = np.zeros((n_pts, 3), dtype=np.float64)
    above = energy >= eg
    eps_i[above, :] = eps_imag_above
    return OpticalData(
        energy=energy,
        eps_real=eps_r,
        eps_imag=eps_i,
        eg=eg,
        eg_da=gap_da,
    )


def test_package_attribution_metadata() -> None:
    assert unislme.__version__ == "0.1.0"
    assert unislme.__author__ == "Dr. Sabir Makhlouf"
    assert unislme.__email__ == "sabir.makhlouf@gmail.com"


def test_analytical_optical_constants_3_plus_4i() -> None:
    """Verify exact n=2, k=1, R=0.2, and alpha for eps = 3 + 4i."""
    energy = np.linspace(0.5, 6.0, 50)
    eps_r = np.full((50, 3), 3.0)
    eps_i = np.full((50, 3), 4.0)
    data = OpticalData(energy=energy, eps_real=eps_r, eps_imag=eps_i, eg=1.0, eg_da=1.0)

    props = compute_optical_properties(data, direction="iso")
    assert np.allclose(props.n, 2.0, atol=1e-12)
    assert np.allclose(props.k, 1.0, atol=1e-12)
    assert np.allclose(props.reflectivity, 0.2, atol=1e-12)

    expected_alpha_m = (4.0 * np.pi * constants.e / (constants.h * constants.c)) * energy * 1.0
    assert np.allclose(props.alpha_m, expected_alpha_m, rtol=1e-12)
    assert np.allclose(props.alpha_cm, expected_alpha_m * 1e-2, rtol=1e-12)


def test_direction_selection_and_scissor_shift() -> None:
    energy = np.linspace(0.5, 6.0, 100)
    eps_r = np.column_stack([np.full(100, 4.0), np.full(100, 9.0), np.full(100, 16.0)])
    eps_i = np.column_stack([np.zeros(100), np.full(100, 2.0), np.full(100, 6.0)])
    data = OpticalData(energy=energy, eps_real=eps_r, eps_imag=eps_i, eg=1.0, eg_da=1.0)

    px = compute_optical_properties(data, direction="x", scissor_ev=0.5)
    pz = compute_optical_properties(data, direction="z", scissor_ev=-0.2)
    piso = compute_optical_properties(data, direction="iso")

    assert np.allclose(px.n, 2.0)
    assert np.allclose(px.energy, energy + 0.5)
    assert px.eg == pytest.approx(1.5)
    assert np.allclose(pz.energy, energy - 0.2)
    assert pz.eg == pytest.approx(0.8)
    assert np.allclose(piso.eps_real, (4.0 + 9.0 + 16.0) / 3.0)
    assert np.allclose(piso.eps_imag, (0.0 + 2.0 + 6.0) / 3.0)


def test_validator_sanitization_and_unit_warning() -> None:
    energy = np.array([2.0, 0.5, 1.5, np.nan, 1.0])
    eps_r = np.column_stack([np.ones(5) * 5.0] * 3)
    eps_i = np.array(
        [
            [1.0, 1.0, 1.0],
            [-0.5, 0.2, 0.3],
            [2.0, 2.0, 2.0],
            [1.0, 1.0, 1.0],
            [np.inf, 1.0, 1.0],
        ]
    )
    data = OpticalData(energy=energy, eps_real=eps_r, eps_imag=eps_i, eg=0.8, eg_da=0.8)

    with pytest.warns(UserWarning) as record:
        clean = validate_optical_data(data)

    messages = " | ".join(str(w.message) for w in record)
    assert "non-finite" in messages.lower()
    assert "unsorted" in messages.lower()
    assert "eps_imag >= 0" in messages.lower()
    assert "rydberg" in messages.lower() or "hartree" in messages.lower()

    assert np.all(np.diff(clean.energy) >= 0.0)
    assert clean.energy.tolist() == [0.5, 1.5, 2.0]
    assert np.all(clean.eps_imag >= 0.0)


def test_shockley_queisser_limit_convergence() -> None:
    """Verify thick strong-absorber SLME at Eg=1.34 eV converges to ~30-34% SQ limit."""
    data = _make_step_absorber(eg=1.34, eg_da=1.34, eps_real_val=10.0, eps_imag_above=500.0)
    res = calculate_slme(
        data,
        thickness_m=1.0e-2,  # 1 cm -> a(E)=1 step function above Eg
        temperature_k=300.0,
        back_reflector="ideal",
        include_reflectivity=False,
    )
    assert 30.0 <= res.slme_percent <= 34.5
    assert res.fr == pytest.approx(1.0)
    assert 995.0 <= res.p_in_w_m2 <= 1005.0


def test_thickness_monotonicity_and_back_reflector() -> None:
    data = _make_step_absorber(eg=1.40, eps_imag_above=2.0)
    thicknesses = [0.05e-6, 0.2e-6, 1.0e-6, 10.0e-6]
    slmes = [calculate_slme(data, thickness_m=L).slme_percent for L in thicknesses]
    jscs = [calculate_slme(data, thickness_m=L).jsc_ma_cm2 for L in thicknesses]

    assert all(slmes[i] < slmes[i + 1] for i in range(len(slmes) - 1))
    assert all(jscs[i] < jscs[i + 1] for i in range(len(jscs) - 1))

    res_ideal = calculate_slme(data, thickness_m=0.2e-6, back_reflector="ideal")
    res_single = calculate_slme(data, thickness_m=0.2e-6, back_reflector="single_pass")
    assert res_ideal.jsc_ma_cm2 > res_single.jsc_ma_cm2
    assert res_ideal.slme_percent > res_single.slme_percent


def test_indirect_gap_penalty_and_fr_override() -> None:
    direct = _make_step_absorber(eg=1.30, eg_da=1.30, eps_imag_above=15.0)
    indirect = _make_step_absorber(eg=1.30, eg_da=1.60, eps_imag_above=15.0)

    r_dir = calculate_slme(direct, thickness_m=1.0e-6, temperature_k=300.0)
    r_ind = calculate_slme(indirect, thickness_m=1.0e-6, temperature_k=300.0)

    assert r_ind.fr < 1.0
    assert r_ind.j0_a_m2 > r_dir.j0_a_m2
    assert r_ind.voc_v < r_dir.voc_v
    assert r_ind.slme_percent < r_dir.slme_percent

    r_ere = calculate_slme(direct, thickness_m=1.0e-6, temperature_k=300.0, fr_override=0.01)
    assert r_ere.fr == pytest.approx(0.01)
    assert r_ere.voc_v < r_dir.voc_v
    assert r_ere.slme_percent < r_dir.slme_percent


def test_reflectivity_loss_reduces_efficiency() -> None:
    data = _make_step_absorber(eg=1.40, eps_real_val=12.0, eps_imag_above=12.0)
    r_no_refl = calculate_slme(data, thickness_m=1.0e-6, include_reflectivity=False)
    r_with_refl = calculate_slme(data, thickness_m=1.0e-6, include_reflectivity=True)

    assert r_with_refl.jsc_ma_cm2 < r_no_refl.jsc_ma_cm2
    assert r_with_refl.slme_percent < r_no_refl.slme_percent


def test_series_and_shunt_resistance_effects_and_jv_curve() -> None:
    data = _make_step_absorber(eg=1.40, eps_imag_above=20.0)
    r_ideal = calculate_slme(data, thickness_m=1.0e-6)
    r_rs = calculate_slme(data, thickness_m=1.0e-6, rs_ohm_cm2=5.0)
    r_rsh = calculate_slme(data, thickness_m=1.0e-6, rsh_ohm_cm2=80.0)
    r_both = calculate_slme(data, thickness_m=1.0e-6, rs_ohm_cm2=3.0, rsh_ohm_cm2=120.0)

    # Series resistance preserves Voc and lowers FF & SLME
    assert r_rs.voc_v == pytest.approx(r_ideal.voc_v, rel=1e-6)
    assert r_rs.ff_percent < r_ideal.ff_percent
    assert r_rs.slme_percent < r_ideal.slme_percent

    # Shunt resistance reduces Voc, FF & SLME
    assert r_rsh.voc_v < r_ideal.voc_v
    assert r_rsh.ff_percent < r_ideal.ff_percent
    assert r_rsh.slme_percent < r_ideal.slme_percent

    # J-V curve consistency
    v, j, p = r_both.calculate_jv_curve(n_points=100)
    assert v.shape == (100,)
    assert j[0] == pytest.approx(r_both.jsc_ma_cm2, rel=1e-4)
    assert abs(j[-1]) < 1e-3
    assert np.max(p) == pytest.approx(r_both.vm_v * r_both.jm_ma_cm2, rel=1e-2)


def test_am15g_am0_and_custom_spectrum(tmp_path: Path) -> None:
    trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")

    wl_15, irr_15, lbl_15 = load_spectrum("am15g")
    assert lbl_15 == "am15g"
    assert trapz(irr_15, wl_15) == pytest.approx(1000.37, abs=1.0)

    wl_0, irr_0, lbl_0 = load_spectrum("am0")
    assert lbl_0 == "am0"
    assert trapz(irr_0, wl_0) == pytest.approx(1361.0, abs=0.5)

    data = _make_step_absorber(eg=1.34, eps_imag_above=25.0)
    r_15 = calculate_slme(data, spectrum="am15g")
    r_0 = calculate_slme(data, spectrum="am0")
    assert r_0.p_in_w_m2 == pytest.approx(1361.0, abs=0.5)
    assert r_0.jsc_ma_cm2 > r_15.jsc_ma_cm2

    custom_csv = tmp_path / "custom_spec.csv"
    custom_csv.write_text(
        "wavelength_nm,irradiance_W_m2_nm\n300,1.0\n500,2.0\n800,1.5\n1200,0.0\n",
        encoding="utf-8",
    )
    r_cust = calculate_slme(data, spectrum=custom_csv)
    assert r_cust.p_in_w_m2 > 0.0
    assert r_cust.slme_percent > 0.0


def test_generic_parser_and_energy_unit_conversions(tmp_path: Path) -> None:
    ry_file = tmp_path / "optics_ry.txt"
    ha_file = tmp_path / "optics_ha.csv"

    ry_grid = np.linspace(0.05, 0.6, 20)
    lines_ry = ["# E(Ry)  Re_eps  Im_eps"]
    for e in ry_grid:
        lines_ry.append(f"{e:.6f}  10.0  2.5")
    ry_file.write_text("\n".join(lines_ry), encoding="utf-8")

    ha_grid = np.linspace(0.02, 0.3, 20)
    lines_ha = ["energy_ha,re_x,im_x,re_y,im_y,re_z,im_z"]
    for e in ha_grid:
        lines_ha.append(f"{e:.6f},8.0,1.0,9.0,2.0,10.0,3.0")
    ha_file.write_text("\n".join(lines_ha), encoding="utf-8")

    d_ry = parse_generic(ry_file, cols="0,1,2", energy_unit="Ry", eg=1.5)
    ry_ev = float(constants.physical_constants["Rydberg constant times hc in eV"][0])
    assert np.allclose(d_ry.energy, ry_grid * ry_ev)
    assert d_ry.eps_real.shape == (20, 3)

    d_ha = parse_generic(ha_file, cols="0,1,2,3,4,5,6", energy_unit="Ha", eg=1.5)
    ha_ev = float(constants.physical_constants["Hartree energy in eV"][0])
    assert np.allclose(d_ha.energy, ha_grid * ha_ev)
    assert np.allclose(d_ha.eps_imag[:, 2], 3.0)


def test_wien2k_vasp_qe_parsers_and_registry(tmp_path: Path) -> None:
    # Registry checks
    for name in ("wien2k", "vasp", "qe", "generic"):
        assert name in PARSER_REGISTRY

    def custom_parser(path: str | Path, eg: float = 1.5) -> OpticalData:
        return _make_step_absorber(eg=eg)

    register_parser("dummy_dft", custom_parser)
    assert "dummy_dft" in PARSER_REGISTRY
    d_custom = parse_optical_file("dummy_dft", "unused.dat", eg=1.45)
    assert d_custom.eg == pytest.approx(1.45)

    # WIEN2k semantic parser: variable header + tetragonal 5-col
    wien_file = tmp_path / "case.epsilon"
    wien_file.write_text(
        "# WIEN2k optic output\n"
        "# Tetragonal symmetry\n"
        "# Energy [eV]  Re_xx  Im_xx  Re_zz  Im_zz\n\n"
        "0.5  10.0  0.1  12.0  0.2\n"
        "2.0  11.0  3.0  13.0  4.0\n"
        "5.0   8.0  1.0   9.0  2.0\n",
        encoding="utf-8",
    )
    d_wien = parse_wien2k(wien_file, eg=1.5)
    assert d_wien.eps_real.shape == (3, 3)
    assert np.allclose(d_wien.eps_real[:, 0], d_wien.eps_real[:, 1])
    assert np.allclose(d_wien.eps_imag[:, 2], [0.2, 4.0, 2.0])

    # VASP vasprun.xml parser with two <dielectricfunction> blocks
    vasp_file = tmp_path / "vasprun.xml"
    vasp_file.write_text(
        """<modeling>
  <dielectricfunction comment="first">
    <imag><array><field>energy</field><field>xx</field><field>yy</field><field>zz</field>
      <set><r>0.0 0.0 0.0 0.0</r><r>4.0 1.0 1.0 1.0</r></set>
    </array></imag>
    <real><array><field>energy</field><field>xx</field><field>yy</field><field>zz</field>
      <set><r>0.0 5.0 5.0 5.0</r><r>4.0 4.0 4.0 4.0</r></set>
    </array></real>
  </dielectricfunction>
  <dielectricfunction comment="second">
    <imag><array><field>energy</field><field>xx</field><field>yy</field><field>zz</field>
      <set><r>0.0 0.0 0.0 0.0</r><r>4.0 9.0 8.0 7.0</r></set>
    </array></imag>
    <real><array><field>energy</field><field>xx</field><field>yy</field><field>zz</field>
      <set><r>0.0 11.0 11.0 11.0</r><r>4.0 10.0 10.0 10.0</r></set>
    </array></real>
  </dielectricfunction>
</modeling>""",
        encoding="utf-8",
    )
    d_vasp_last = parse_vasp(vasp_file, block_index=-1, eg=1.4)
    d_vasp_first = parse_vasp(vasp_file, block_index=0, eg=1.4)
    assert d_vasp_last.eps_imag[1, 0] == pytest.approx(9.0)
    assert d_vasp_first.eps_imag[1, 0] == pytest.approx(1.0)

    # Quantum ESPRESSO parser + energy mismatch error
    epsr = tmp_path / "epsr_test.dat"
    epsi = tmp_path / "epsi_test.dat"
    epsi_bad = tmp_path / "epsi_bad.dat"
    epsr.write_text("# E eps_x eps_y eps_z\n1.0 10 10 10\n4.0 8 8 8\n", encoding="utf-8")
    epsi.write_text("# E eps_x eps_y eps_z\n1.0 0.1 0.1 0.1\n4.0 5.0 5.0 5.0\n", encoding="utf-8")
    epsi_bad.write_text("# E eps_x eps_y eps_z\n1.0 0.1 0.1 0.1\n4.5 5.0 5.0 5.0\n", encoding="utf-8")

    d_qe = parse_qe(epsr, eg=1.4)
    assert d_qe.eps_imag[1, 1] == pytest.approx(5.0)
    with pytest.raises(ValueError, match="do not match"):
        parse_qe(epsr, epsi_bad, eg=1.4)


def test_wien2k_drude_intraband_warning(tmp_path: Path) -> None:
    """Verify parse_wien2k emits UserWarning on Drude/intraband header or negative low-E eps_real."""
    drude_hdr = tmp_path / "metal_hdr.epsilon"
    drude_hdr.write_text(
        "# WIEN2k optical dielectric tensor\n"
        "# Intraband contributions added\n"
        "# Energy [eV]  Re_xx  Im_xx\n"
        "0.1  -45.0  30.0\n"
        "1.0    2.0   5.0\n"
        "4.0    4.0   1.0\n",
        encoding="utf-8",
    )
    with pytest.warns(UserWarning) as rec:
        parse_wien2k(drude_hdr, eg=0.0)
    joined = " | ".join(str(w.message) for w in rec).lower()
    assert "intraband" in joined or "drude" in joined

    drude_neg = tmp_path / "metal_neg.epsilon"
    drude_neg.write_text(
        "# Energy [eV]  Re_xx  Im_xx\n"
        "0.2  -12.5  8.0\n"
        "1.5    4.0  2.0\n",
        encoding="utf-8",
    )
    with pytest.warns(UserWarning, match="(?i)drude|metallic"):
        parse_wien2k(drude_neg, eg=0.0)

    # Verify authentic WIEN2k semiconducting header ("No intraband contributions added") does NOT warn
    semi_hdr = tmp_path / "semi.epsilon"
    semi_hdr.write_text(
        "# Lorentzian broadening with gamma= 0.030000 [eV]\n"
        "# No intraband contributions added\n"
        "# Energy [eV] Re_eps_xx Im_eps_xx\n"
        "0.1  5.0  0.0\n"
        "2.0  6.0  1.5\n",
        encoding="utf-8",
    )
    import warnings as _warnings
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        d_semi = parse_wien2k(semi_hdr, eg=1.5)
    assert not any("drude" in str(w.message).lower() or "intraband" in str(w.message).lower() for w in caught)
    assert d_semi.eps_real[0, 0] == pytest.approx(5.0)


def test_2d_sweep_csv_and_plot(tmp_path: Path) -> None:
    data = _make_step_absorber(eg=1.34, eps_imag_above=15.0)
    csv_out = tmp_path / "sweep.csv"
    png_out = tmp_path / "sweep.png"

    res = run_2d_sweep(
        data,
        x_name="thickness_um",
        x_values=[0.2, 1.0, 5.0],
        y_name="temperature",
        y_values=[280.0, 320.0],
        metric="slme",
        csv_path=csv_out,
        plot_path=png_out,
    )
    assert res.grid.shape == (2, 3)
    assert csv_out.is_file()
    assert png_out.is_file() and png_out.stat().st_size > 1000
    # Higher thickness increases SLME; higher temperature decreases SLME
    assert res.grid[0, 2] > res.grid[0, 0]
    assert res.grid[0, 1] > res.grid[1, 1]


def test_cli_cite_and_end_to_end_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_cite = cli_main(["--cite"])
    assert rc_cite == 0
    out_cite = capsys.readouterr().out
    assert "Dr. Sabir Makhlouf" in out_cite
    assert "sabir.makhlouf@gmail.com" in out_cite
    assert "@software{makhlouf2026unislme" in out_cite

    # Also test console script / module CLI invocation
    proc = subprocess.run(
        [sys.executable, "-m", "unislme.cli", "--cite"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "UniSLME v0.1.0" in proc.stdout

    # Test --config + CLI override + CSV/TeX/PNG output
    spec_file = tmp_path / "optics.csv"
    en = np.linspace(0.2, 6.0, 200)
    rows = ["E,Re,Im"] + [f"{e:.4f},11.0,{18.0 if e >= 1.4 else 0.0}" for e in en]
    spec_file.write_text("\n".join(rows), encoding="utf-8")

    cfg_file = tmp_path / "params.json"
    cfg_file.write_text(
        json.dumps(
            {
                "code": "generic",
                "input": str(spec_file),
                "cols": "0,1,2",
                "eg": 1.4,
                "temp": 350.0,
                "thickness": ["0.5", "1.0"],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "cli_out"
    rc = cli_main(
        [
            "--config",
            str(cfg_file),
            "--temp",
            "300.0",
            "--output-dir",
            str(out_dir),
            "--plot",
        ]
    )
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "Dr. Sabir Makhlouf" in out_text
    assert (out_dir / "slme_results.csv").is_file()
    assert (out_dir / "slme_results.tex").is_file()
    assert (out_dir / "absorption.png").is_file()
    assert (out_dir / "slme_vs_thickness.png").is_file()
    assert (out_dir / "jv_curve.png").is_file()
