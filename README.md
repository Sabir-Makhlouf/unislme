# UniSLME

**Unified SLME and Photovoltaic Post-Processor for WIEN2k, VASP, Quantum ESPRESSO, and Generic DFT Codes**

[![CI](https://github.com/sabirmakhlouf/unislme/actions/workflows/ci.yml/badge.svg)](https://github.com/sabirmakhlouf/unislme/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`UniSLME` computes the Spectroscopic Limited Maximum Efficiency (SLME; Yu & Zunger, *Phys. Rev. Lett.* **108**, 068701, 2012) and full photovoltaic device metrics ($J_{\mathrm{sc}}$, $V_{\mathrm{oc}}$, $\mathrm{FF}$, $J\text{--}V$ curves) from first-principles complex dielectric tensors $\varepsilon(\omega) = \varepsilon_1(\omega) + i\varepsilon_2(\omega)$ across major DFT codes.

---

## Features

- **Unified Multi-Code Parsers (Stdlib + NumPy only):**
  - **WIEN2k** (`case.epsilon`): semantic parser auto-detecting cubic (1-component), tetragonal/hexagonal (2-component), and orthorhombic (3-component) symmetries without hardcoded `skiprows`.
  - **VASP** (`vasprun.xml`): XML parser extracting `<dielectricfunction>` (configurable `--block-index`, default `-1`) and optional eigenvalues.
  - **Quantum ESPRESSO** (`epsr_*.dat` & `epsi_*.dat`): dual-file parser with energy-grid consistency validation.
  - **Generic** (`--cols`): column-selectable parser for any whitespace/CSV optical file (CASTEP, ABINIT, Elk, GPAW, etc.) with automatic `eV`, `Ry`, `Ha` unit conversion.
  - **Extensible Registry**: `PARSER_REGISTRY` + `register_parser(name, func)`.
- **Automatic Data Validation (`validate_optical_data`):**
  - Auto-sorts unsorted energy grids, removes `NaN`/`Inf` rows, enforces $\varepsilon_2 \ge 0$, and warns if energy ranges suggest Hartree/Rydberg instead of eV.
- **Maximum Researcher Parameter Flexibility:**
  - Crystallographic direction (`iso`, `x`, `y`, `z`, or `all` comparison)
  - Positive/negative rigid scissor shifts (`--scissor`)
  - Fundamental ($E_g$) and direct-allowed ($E_g^{\mathrm{da}}$) gaps with sub-bandgap smearing cutoff ($\alpha(E < E_g) = 0$)
  - Absorber thickness lists or ranges (`start:stop:num`) and temperature ($T$)
  - Back-reflector geometry (`ideal` double-pass $1 - e^{-2\alpha L}$ vs `single_pass` $1 - e^{-\alpha L}$)
  - Optional normal-incidence front-surface reflectivity loss $(1 - R(E))$
  - Manual radiative efficiency override (`--fr-override`) for experimental External Radiative Efficiency (ERE)
  - Non-ideal diode series ($R_s$) and shunt ($R_{\mathrm{sh}}$) resistance numerical $J\text{--}V$ solver
  - Solar spectra: built-in NREL ASTM G173-03 (`am15g`), space 5778 K blackbody scaled to 1361 W/m$^2$ (`am0`), or any custom CSV
- **2D Parameter Sweeps & Publication Outputs:**
  - Maps SLME, $J_{\mathrm{sc}}$, $V_{\mathrm{oc}}$, or $\mathrm{FF}$ across any two parameters (`run_2d_sweep`)
  - Exports terminal tables, `slme_results.csv`, `booktabs` LaTeX tables (`slme_results.tex`), and 300 DPI PNG figures

---

## Installation

```bash
pip install -e .
```

For development and running tests:

```bash
pip install -e ".[dev]"
pytest -v
```

---

## CLI Quickstart

```bash
# VASP calculation with scissor correction, reflectivity loss, and plots
unislme --code vasp --input vasprun.xml --eg 1.42 --eg-da 1.42 --scissor 0.6 \
        --thickness 0.5 1.0 2.0 5.0 --temp 300 --include-reflectivity --plot

# WIEN2k anisotropic comparison across x, y, z, and iso
unislme --code wien2k --input case.epsilon --eg 1.12 --eg-da 1.55 \
        --direction all --thickness 0.1:10:25 --plot

# Quantum ESPRESSO with explicit epsi file and finite series/shunt resistances
unislme --code qe --input epsr_mat.dat --epsi epsi_mat.dat \
        --eg 1.50 --rs 1.5 --rsh 1000 --spectrum am0 --plot

# Generic whitespace/CSV output in Rydbergs (columns: E, Re_eps, Im_eps)
unislme --code generic --input optics.txt --cols 0,1,2 --energy-unit Ry --eg 1.60

# 2D Parameter Sweep (Thickness vs Temperature)
unislme --code generic --input optics.csv --eg 1.34 \
        --sweep-x thickness_um:0.1:5.0:20 --sweep-y temperature:260:380:16 --plot

# Load settings from JSON config (overridable by CLI flags)
unislme --config params.json --temp 320

# Print academic citation and BibTeX entry
unislme --cite
```

---

## Python API Quickstart

```python
from unislme import parse_vasp, calculate_slme, run_2d_sweep
import numpy as np

data = parse_vasp("vasprun.xml", eg=1.42, eg_da=1.42)
res = calculate_slme(
    data,
    thickness_m=1.0e-6,
    temperature_k=300.0,
    direction="iso",
    back_reflector="ideal",
    include_reflectivity=True,
    rs_ohm_cm2=0.5,
    rsh_ohm_cm2=2000.0,
)
print(f"SLME = {res.slme_percent:.2f}%, Jsc = {res.jsc_ma_cm2:.2f} mA/cm2, Voc = {res.voc_v:.3f} V")

sweep = run_2d_sweep(
    data,
    x_name="thickness_um",
    x_values=np.linspace(0.2, 5.0, 20),
    y_name="temperature",
    y_values=np.linspace(260.0, 380.0, 15),
    csv_path="sweep.csv",
    plot_path="sweep_heatmap.png",
)
```

---

## Automated Benchmark Pipeline

To reproduce the zero-recalculation benchmark against open-access NIST JARVIS-DFT data and generate all paper-ready LaTeX tables and 300 DPI figures in `paper_outputs/`:

```bash
python scripts/run_paper_benchmark.py
```

---

## License & Attribution

Released under the [MIT License](LICENSE).  
Copyright (c) 2026 Dr. Sabir Makhlouf (`sabir.makhlouf@gmail.com`).

### Citation

If you use `UniSLME` in published research, please cite:

> S. Makhlouf, *"UniSLME: A Unified Post-Processing Tool for Photovoltaic Efficiency from First-Principles Calculations"* (2026).

```bibtex
@software{makhlouf2026unislme,
  author       = {Makhlouf, Sabir},
  title        = {{UniSLME: A Unified Post-Processing Tool for Photovoltaic Efficiency from First-Principles Calculations}},
  year         = {2026},
  version      = {0.1.0},
  email        = {sabir.makhlouf@gmail.com},
  license      = {MIT}
}
```
