# unislme

**WIEN2k-native Spectroscopic Limited Maximum Efficiency (SLME) and Extended Detailed-Balance Parametric Photovoltaic Analysis**

- **Version:** `0.2.0`
- **Author:** Dr. Sabir Makhlouf (`sabir.makhlouf@gmail.com`)
- **Affiliation:** LMSSEF Laboratory, Department of Material Sciences, University of Larbi Ben M'hidi, Oum El Bouaghi, 04000, Algeria
- **License:** MIT
- **DOI:** [10.5281/zenodo.25614824](https://doi.org/10.5281/zenodo.25614824)
- **Repository:** https://github.com/Sabir-Makhlouf/unislme

## Overview

`unislme` is dedicated exclusively to **WIEN2k** optics outputs (`*.epsilon` from `optic` + `joint` + `kram`) paired with automatically discovered `*.scf`, `*.energy`, `*.struct`, `*.inop`, and `*.inkram` files. No hardcoded `<formula>.epsilon` names are assumed, and no untested VASP or Quantum ESPRESSO parsers are bundled.

### Key Scientific Features
- **Exact Hemispherical Detailed Balance (SI units via `scipy.constants`):**
  $$\Phi_{\mathrm{bb}}(E, T) = \frac{2\pi E^2}{h^3 c^2 \left[\exp(E / k_B T) - 1\right]}, \qquad J_{0,r} = e \, f_{\mathrm{rear}} \int a(E)\,\Phi_{\mathrm{bb}}(E, T)\,dE$$
  with no double-counted $\pi$ factor. Ideal rear reflector uses path $2L$ and $f_{\mathrm{rear}} = 1$; single-pass slab uses path $L$ and $f_{\mathrm{rear}} = 2$ (configurable).
- **Official Bundled Reference Solar Spectra:**
  - `unislme/data/am15g.csv`: **ASTM G173-03 AM1.5G** global tilt ($1000.37\ \mathrm{W\,m^{-2}}$).
  - `unislme/data/am0.csv`: **ASTM E490-00a AM0** extraterrestrial ($1366.09\ \mathrm{W\,m^{-2}}$) — no blackbody approximation.
- **Extended Single-Diode Solver (`scipy.optimize.brentq`):**
  Distinguishes photogenerated current $J_{\mathrm{ph}} = e \int a(E)\Phi_{\mathrm{sun}}(E)\,dE$ from actual short-circuit current $J_{\mathrm{sc}} = J(V=0)$ under finite $R_s$, finite $R_{\mathrm{sh}}$, and ideality factor $n_{\mathrm{id}}$, while keeping ideal `slme_percent` separate from extended `efficiency_percent` ($\eta$).
- **Differential Kramers–Kronig ($\Delta$-KK) & Rigid Scissor Operators:**
  Preserves WIEN2k's finite-`EMAX` high-energy dielectric background while enforcing Kramers–Kronig consistency with optional matrix-element rescaling $(E_{\mathrm{old}}/E_{\mathrm{new}})^2$.
- **Semantic WIEN2k Parser & Non-Silent `ValidationReport`:**
  Supports 1-, 2-, and 3-component diagonal dielectric tensors (`xx`, `xx/zz` with `yy=xx`, and `xx/yy/zz`), cross-checks metadata across paired files, never modifies data silently, and includes a calibrated metallic/Drude detector.
- **Automated Paper & Supplementary Information Pipeline:**
  `scripts/run_wien2k_paper_pipeline.py` generates all CSV tables, booktabs LaTeX tables, `provenance.json`, and 300 DPI figures in `paper_outputs_v2/`.

## Installation

```bash
pip install -e ".[dev]"
```

## CLI Usage

```bash
# Print citation and BibTeX
unislme --cite

# Analyze a WIEN2k folder (auto-discovers *.epsilon and paired files)
unislme wien2k_inputs/GaAs_mBJ --thickness 0.5 1 5 50 --plot gaas_summary.png

# Apply Differential Kramers-Kronig scissor to a PBE calculation
unislme wien2k_inputs/GaAs_PBE --eg 0.5043 --eg-da 0.5043 --scissor-ev 1.2061 --scissor-mode kk --subgap-cutoff on

# Run from a JSON config file
unislme --config run_config.json
```

## Reproducing the Benchmark & Paper Outputs

```bash
pytest -v
python scripts/run_wien2k_paper_pipeline.py
python -m build
```

## Citation

```bibtex
@software{makhlouf_unislme_2026,
  author    = {Makhlouf, Sabir},
  title     = {unislme: WIEN2k-native SLME and extended detailed-balance PV analysis},
  version   = {0.2.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25614824},
  url       = {https://github.com/Sabir-Makhlouf/unislme}
}
```
