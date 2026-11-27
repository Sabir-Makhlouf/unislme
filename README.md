# UniSLME

[![PyPI version](https://img.shields.io/pypi/v/unislme.svg)](https://pypi.org/project/unislme/)
[![Python versions](https://img.shields.io/pypi/pyversions/unislme.svg)](https://pypi.org/project/unislme/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24587150.svg)](https://doi.org/10.5281/zenodo.24587150)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**UniSLME** (*Unified Spectroscopic Limited Maximum Efficiency*) is a lightweight, modular, and publication-ready Python post-processing package for evaluating the **Spectroscopic Limited Maximum Efficiency (SLME)** and realistic photovoltaic device performance directly from first-principles Density Functional Theory (DFT) optical dielectric outputs.

Designed for computational materials scientists, **UniSLME** bridges the gap between raw DFT optical spectra (**WIEN2k**, **VASP**, **Quantum ESPRESSO**, and generic DFT codes) and realistic solar cell characterization, offering full researcher control over optical, thermodynamic, and electrical device parameters.

---

## Table of Contents
1. [Key Features](#key-features)
2. [Theoretical Background & Physics Engine](#theoretical-background--physics-engine)
3. [Supported DFT Codes](#supported-dft-codes)
4. [Installation](#installation)
5. [Command-Line Interface (CLI) Guide](#command-line-interface-cli-guide)
6. [Python API Usage](#python-api-usage)
7. [Benchmark Validation](#benchmark-validation)
8. [Repository Structure](#repository-structure)
9. [Citation](#citation)
10. [License & Author](#license--author)

---

## Key Features

- **Unified Multi-Code Parsers:** Native, dependency-light (Stdlib + NumPy) parsers for **WIEN2k** (`case.epsilon`), **VASP** (`vasprun.xml`), **Quantum ESPRESSO** (`epsr_*.dat`, `epsi_*.dat`), and a flexible **Generic** parser (`--code generic`) supporting arbitrary column indices and automatic energy unit conversion ($\text{eV}$, $\text{Ry}$, $\text{Ha}$).
- **Physics-Aware Validation & Drude Detector:** Automatically sorts energy grids, enforces $\varepsilon_2(E) \ge 0$, zeros out sub-bandgap DFT smearing artifacts ($\alpha(E) = 0$ for $E < E_g$), and emits a `UserWarning` when metallic/Drude intraband contributions are detected (since SLME is strictly valid for semiconducting absorbers).
- **Complete Optical & Device Flexibility:**
  - **Crystallographic Anisotropy:** Evaluate isotropic averages (`iso`) or individual Cartesian components (`x`, `y`, `z`, or `all`).
  - **Scissor Operator:** Apply rigid energy shifts (`--scissor`) to correct PBE band gaps toward HSE06, TB-mBJ, or GW values without re-running DFT optics.
  - **Surface Reflectivity & Back-Reflector:** Account for normal-incidence front-surface reflection loss $(1 - R(E))$ and toggle between an ideal back-reflector ($2L$ optical path) and single-pass absorption ($L$ optical path).
  - **Realistic Diode Modeling:** Go beyond the ideal limit by specifying finite series resistance ($R_s$), shunt resistance ($R_{\mathrm{sh}}$), and custom External Radiative Efficiency (`--fr-override`).
  - **Multi-Spectrum Support:** Built-in **AM1.5G** (ASTM G173-03 terrestrial standard), **AM0** (space photovoltaics, $1361\ \mathrm{W/m^2}$), or any user-supplied CSV illumination spectrum (e.g., indoor LED).
- **2D Parameter Sweeps & Config Files:** Run automated 2D design-space mappings (e.g., Thickness vs. Temperature or Scissor Shift vs. Thickness) and save/load reproducible JSON configurations (`--config`).
- **Publication-Ready Outputs:** Automatically exports terminal summary tables, clean `.csv` datasets, booktabs-formatted `.tex` LaTeX tables, and 300 DPI journal-quality figures ($\alpha(E)$, SLME vs. $L$, $J\text{--}V$ curves, and 2D contour heatmaps).

---

## Theoretical Background & Physics Engine

From the complex dielectric function $\varepsilon(E) = \varepsilon_1(E) + i\varepsilon_2(E)$ computed by DFT, **UniSLME** calculates the refractive index $n(E)$, extinction coefficient $k(E)$, optical absorption coefficient $\alpha(E)$, and normal-incidence reflectivity $R(E)$:

$$n(E) = \sqrt{\frac{\sqrt{\varepsilon_1^2 + \varepsilon_2^2} + \varepsilon_1}{2}}, \qquad k(E) = \sqrt{\frac{\sqrt{\varepsilon_1^2 + \varepsilon_2^2} - \varepsilon_1}{2}}$$

$$\alpha(E) = \frac{2 E k(E)}{\hbar c}, \qquad R(E) = \frac{(n - 1)^2 + k^2}{(n + 1)^2 + k^2}$$

Following the Yu & Zunger (2012) SLME formalism, the absorptivity $a(E)$ of a thin-film absorber of thickness $L$ is given by:

$$a(E) = \begin{cases} \left(1 - R_{\mathrm{surf}}(E)\right)\left(1 - e^{-2\alpha(E)L}\right) & \text{(ideal back-reflector)} \\ \left(1 - R_{\mathrm{surf}}(E)\right)\left(1 - e^{-\alpha(E)L}\right) & \text{(single-pass)} \end{cases}$$

where $R_{\mathrm{surf}}(E) = R(E)$ if `--include-reflectivity` is enabled, and $0$ otherwise. The short-circuit current density $J_{\mathrm{sc}}$ and radiative recombination current density $J_0^r$ are obtained by integrating over the incident solar photon flux $I_{\mathrm{sun}}(E)$ and the blackbody photon flux $I_{\mathrm{bb}}(E, T)$ at temperature $T$:

$$J_{\mathrm{sc}} = e \int_0^\infty a(E) I_{\mathrm{sun}}(E)\,dE, \qquad J_0^r = e \pi \int_0^\infty a(E) I_{\mathrm{bb}}(E, T)\,dE$$

The fraction of radiative recombination $f_r$ accounts for the direct-allowed ($E_g^{\mathrm{da}}$) versus fundamental ($E_g$) band gap penalty:

$$f_r = \exp\!\left(-\frac{E_g^{\mathrm{da}} - E_g}{k_B T}\right), \qquad J_0 = \frac{J_0^r}{f_r}$$

*(Researchers may also override $f_r$ directly via `--fr-override` to model experimental External Radiative Efficiency).*

Finally, **UniSLME** solves the diode current-voltage ($J\text{--}V$) equation—supporting both ideal ($R_s = 0, R_{\mathrm{sh}} = \infty$) and realistic non-ideal resistances:

$$J(V) = J_{\mathrm{sc}} - J_0 \left[\exp\!\left(\frac{e(V + J R_s)}{k_B T}\right) - 1\right] - \frac{V + J R_s}{R_{\mathrm{sh}}}$$

The maximum power point $(V_m, J_m)$, open-circuit voltage $V_{\mathrm{oc}}$, fill factor $\mathrm{FF}$, and efficiency $\eta$ (SLME) are extracted numerically:

$$\mathrm{SLME} = \frac{\max_V [V \cdot J(V)]}{P_{\mathrm{in}}}, \qquad \mathrm{FF} = \frac{V_m J_m}{V_{\mathrm{oc}} J_{\mathrm{sc}}}$$

---

## Supported DFT Codes

| Code Flag | DFT Software | Input File(s) | Notes |
| :--- | :--- | :--- | :--- |
| `wien2k` | **WIEN2k** | `case.epsilon` | Semantic header parsing; auto-handles cubic (1), tetragonal/hexagonal (2), and orthorhombic (3) tensors; includes Drude/intraband detector. |
| `vasp` | **VASP** | `vasprun.xml` | Extracts `<dielectricfunction>` blocks using Python's built-in `xml.etree.ElementTree`. |
| `qe` | **Quantum ESPRESSO** | `epsr_*.dat`, `epsi_*.dat` | Parses `epsilon.x` outputs with automatic energy-grid consistency verification. |
| `generic` | **CASTEP, ABINIT, Elk, CSV** | Any text/CSV file | Custom column mapping (`--cols`) with automatic energy conversion (`eV`, `Ry`, `Ha`). |

---

## Installation

### From PyPI (Recommended)
Requires **Python $\ge 3.10$**:

```bash
pip install unislme
```

Verify the installation and display citation details:

```bash
unislme --cite
```

### From Source (Development & Testing)
```bash
git clone https://github.com/Sabir-Makhlouf/unislme.git
cd unislme
pip install -e ".[dev]"
pytest -v
```

---

## Command-Line Interface (CLI) Guide

### Core CLI Parameters

| Flag | Description | Default |
| :--- | :--- | :--- |
| `--code` | Input DFT code (`wien2k`, `vasp`, `qe`, `generic`) | *Required* |
| `--input` | Path to primary optical file (`vasprun.xml`, `case.epsilon`, `epsr_*.dat`, etc.) | *Required* |
| `--epsi` | Path to imaginary dielectric file (for Quantum ESPRESSO `epsi_*.dat`) | Auto-inferred |
| `--cols` | Column indices for `generic` parser (e.g., `0,1,2` or `0,1,2,3,4,5,6`) | `0,1,2` |
| `--energy-unit` | Input energy unit for `generic` parser (`eV`, `Ry`, `Ha`) | `eV` |
| `--eg` | Fundamental band gap $E_g$ in $\text{eV}$ | *Required* |
| `--eg-da` | Direct-allowed band gap $E_g^{\mathrm{da}}$ in $\text{eV}$ | Equals `--eg` |
| `--scissor` | Rigid scissor operator shift in $\text{eV}$ | `0.0` |
| `--direction` | Optical tensor axis (`iso`, `x`, `y`, `z`, `all`) | `iso` |
| `--thickness` | Absorber thickness in $\mu\text{m}$ (space-separated list or `start:stop:num`) | `1.0` |
| `--temp` | Device operating temperature in $\text{K}$ | `300.0` |
| `--back-reflector` | Back-reflector mode (`ideal` or `single_pass`) | `ideal` |
| `--include-reflectivity` | Include front-surface reflection loss $(1 - R(E))$ | `False` |
| `--fr-override` | Override theoretical $f_r$ with custom ERE value in $(0, 1]$ | `None` |
| `--rs` | Series resistance $R_s$ in $\Omega\cdot\text{cm}^2$ | `0.0` |
| `--rsh` | Shunt resistance $R_{\mathrm{sh}}$ in $\Omega\cdot\text{cm}^2$ | `inf` |
| `--spectrum` | Illumination spectrum (`am15g`, `am0`, or path to custom CSV) | `am15g` |
| `--config` | Path to JSON parameter configuration file (overridable by CLI flags) | `None` |
| `--sweep-x`, `--sweep-y` | 2D parameter sweep axes (e.g., `thickness:0.05:20:30` vs `temp:250:400:25`) | `None` |
| `--plot` | Export 300 DPI publication-ready figures | `False` |
| `--cite` | Print BibTeX citation and exit | `False` |

### Practical Examples

```bash
# 1. VASP calculation with scissor correction, surface reflectivity loss, and 300 DPI plots
unislme --code vasp --input vasprun.xml --eg 1.42 --eg-da 1.42 --scissor 0.6 \
        --thickness 0.5 1.0 2.0 5.0 --temp 300 --include-reflectivity --plot

# 2. WIEN2k anisotropic comparison across x, y, z, and isotropic average
unislme --code wien2k --input examples/wien2k_case.epsilon --eg 3.076 \
        --direction all --thickness 0.1:10:25 --plot

# 3. Quantum ESPRESSO with finite series/shunt resistances under space AM0 spectrum
unislme --code qe --input epsr_mat.dat --epsi epsi_mat.dat \
        --eg 1.50 --rs 1.5 --rsh 1000 --spectrum am0 --plot

# 4. Generic text/CSV optical file in Rydbergs (columns: Energy, Re_eps, Im_eps)
unislme --code generic --input optics.txt --cols 0,1,2 --energy-unit Ry --eg 1.60

# 5. 2D parameter sweep (Thickness vs. Temperature) with contour heatmap
unislme --code vasp --input vasprun.xml --eg 1.321 --eg-da 1.321 \
        --sweep-x thickness:0.05:20:30 --sweep-y temp:250:400:25 --plot
```

---

## Python API Usage

**UniSLME** can also be integrated directly into high-throughput screening workflows:

```python
from unislme.parsers.registry import get_parser
from unislme.core.optics import compute_optical_properties
from unislme.core.slme import calculate_slme

# 1. Parse optical dielectric tensor (wien2k, vasp, qe, or generic)
parser = get_parser("wien2k")
opt_data = parser("examples/wien2k_case.epsilon", eg=3.076, eg_da=3.076)

# 2. Compute optical constants (n, k, alpha, R) along isotropic average
optics = compute_optical_properties(opt_data, direction="iso", scissor_ev=0.0)

# 3. Evaluate SLME at L = 1.0 um, T = 300 K under AM1.5G
result = calculate_slme(
    energy_ev=optics["energy"],
    alpha_m=optics["alpha_m"],
    eg=opt_data.eg,
    eg_da=opt_data.eg_da,
    thickness_m=1.0e-6,
    temperature_k=300.0,
    reflectivity=optics["R"],
    include_reflectivity=False,
    rs_ohm_cm2=0.0,
    rsh_ohm_cm2=float("inf"),
    spectrum="am15g",
)

print(f"SLME = {result.slme_percent:.2f}% | Jsc = {result.jsc_ma_cm2:.2f} mA/cm^2 | Voc = {result.voc_v:.3f} V | FF = {result.ff_percent:.2f}%")
```

---

## Benchmark Validation

### 1. NIST JARVIS-DFT Parity Validation
**UniSLME** was rigorously benchmarked against open-access **NIST JARVIS-DFT** (TB-mBJ) optical dielectric datasets across 5 diverse semiconductors covering direct, indirect, anisotropic tetragonal, and orthorhombic perovskite classes:

| Material | JARVIS ID | Crystal Class | $E_g$ ($\text{eV}$) | $E_g^{\mathrm{da}}$ ($\text{eV}$) | $\text{SLME}_{\mathrm{ref}}$ (%) | $\text{SLME}_{\mathrm{Uni}}$ (%) | $|\Delta|$ (%) | $\text{SLME}_{1\mu\text{m}}$ (%) | $V_{\mathrm{oc}}$ ($\text{V}$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\mathrm{GaAs}$ | `JVASP-1174` | Direct (Cubic $F\bar{4}3m$) | 1.321 | 1.321 | 33.73 | 33.73 | 0.00 | 33.10 | 1.064 |
| $\mathrm{GaP}$ | `JVASP-1393` | Indirect (Cubic $F\bar{4}3m$) | 2.373 | 2.751 | 15.10 | 15.09 | 0.01 | 11.90 | 1.671 |
| $\mathrm{CdTe}$ | `JVASP-23` | Direct (Cubic $F\bar{4}3m$) | 1.640 | 1.640 | 30.38 | 30.36 | 0.02 | 29.94 | 1.362 |
| $\mathrm{CuInSe_2}$ | `JVASP-8554` | Anisotropic (Tetragonal $I\bar{4}2d$) | 0.644 | 0.644 | 21.27 | 21.31 | 0.04 | 20.48 | 0.437 |
| $\mathrm{SrZrS_3}$ | `JVASP-21271` | Perovskite (Orthorhombic $Pnma$) | 1.677 | 1.677 | 29.61 | 29.60 | 0.01 | 29.37 | 1.397 |

- **Statistical Agreement (JARVIS protocol: $L = 50\ \mu\text{m}, T = 293.15\ \text{K}$):**
  - $R^2 = 0.999991$
  - $\mathrm{MAE} = 0.016\%$
  - $\mathrm{RMSE} = 0.021\%$

### 2. Open-Access NOMAD WIEN2k Interoperability
Real-world **WIEN2k** interoperability was independently verified on an open-access non-metallic **NOMAD** calculation ($\mathrm{Si_{21}Ti_{11}O_{64}}$, Entry ID `cGInlR6MvRudK_RTlofIAYy79dJz`, $E_g = 3.076\ \text{eV}$, `# No intraband contributions added`), cleanly resolving crystallographic anisotropy at $L = 1.0\ \mu\text{m}, T = 300\ \text{K}$: $\mathrm{SLME}_{\mathrm{iso}} = 1.19\%$ ($x$: $1.13\%$, $y$: $1.20\%$, $z$: $1.22\%$, $V_{\mathrm{oc}} = 2.706\ \text{V}$).

All reproducible benchmark scripts, provenance records (`provenance.json`), LaTeX tables, and 300 DPI figures are provided in `scripts/` and `paper_outputs/`.

---

## Repository Structure

```text
unislme/
├── unislme/
│   ├── core/          # optics.py, validator.py, slme.py, sweep.py
│   ├── parsers/       # wien2k.py, vasp.py, qe.py, generic.py, registry.py
│   ├── data/          # am15g.csv (ASTM G173-03 standard spectrum)
│   ├── plotting.py    # 300 DPI publication plotting suite
│   └── cli.py         # Command-line interface & citation banner
├── scripts/           # run_paper_benchmark.py (automated JARVIS & NOMAD pipeline)
├── examples/          # wien2k_case.epsilon (open NOMAD WIEN2k dataset)
├── paper_outputs/     # Reproducible LaTeX tables, CSVs, provenance.json & 300 DPI figures
├── tests/             # Unit, physical, analytical, and parser tests (pytest)
├── CITATION.cff       # GitHub Citation File Format metadata
├── LICENSE            # MIT License
└── pyproject.toml     # Package build and dependency configuration
```

---

## Citation

If you use **UniSLME** in your published research, please cite it using the metadata below (also accessible via `unislme --cite` or GitHub's **"Cite this repository"** button):

```bibtex
@software{makhlouf2026unislme,
  author    = {Makhlouf, Sabir},
  title     = {UniSLME: A Unified Post-Processing Tool for Photovoltaic Efficiency from First-Principles Calculations},
  version   = {0.1.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24587150},
  url       = {https://doi.org/10.5281/zenodo.24587150}
}
```

---

## License & Author

- **Author:** Dr. Sabir Makhlouf (`sabir.makhlouf@gmail.com`)
- **License:** Released under the **MIT License** — Copyright (c) 2026 Dr. Sabir Makhlouf. See [LICENSE](LICENSE) for full details.
