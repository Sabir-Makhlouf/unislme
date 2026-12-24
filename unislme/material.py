"""High-level helper: WIEN2k folder -> validated, direction-resolved optics."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .core.optics import apply_scissor, optical_constants
from .core.validator import ValidationReport, validate_optical_data
from .parsers.wien2k import Wien2kCalculation, load_wien2k_folder


@dataclass
class Material:
    name: str
    calc: Wien2kCalculation
    report: ValidationReport
    energy_ev: np.ndarray
    eps: dict                     # direction -> (eps1, eps2)
    optics: dict                  # direction -> optical_constants dict
    eg_ev: float | None = None
    eg_da_ev: float | None = None
    scissor: dict = field(default_factory=dict)

    def alpha(self, direction: str = "iso") -> np.ndarray:
        return self.optics[direction]["alpha_cm"]

    def reflectivity(self, direction: str = "iso") -> np.ndarray:
        return self.optics[direction]["R"]


def prepare_material(folder: str | Path, name: str | None = None, eg_ev: float | None = None,
                     eg_da_ev: float | None = None, scissor_ev: float = 0.0, scissor_mode: str = "kk",
                     rescale_matrix_elements: bool = True, warn: bool = True) -> Material:
    calc = load_wien2k_folder(folder)
    ep = calc.epsilon
    t = ep.tensor()
    comps = ["xx", "yy", "zz"]
    e1 = np.column_stack([t[k][0] for k in comps])
    e2 = np.column_stack([t[k][1] for k in comps])
    E, e1, e2, rep = validate_optical_data(ep.energy, e1, e2, ep.header, source=str(ep.path), warn=warn)
    if eg_ev is None and calc.scf:
        eg_ev = calc.scf.get("gap_ev")
    eps = {k: (e1[:, i], e2[:, i]) for i, k in enumerate(comps)}
    eps["iso"] = (e1.mean(axis=1), e2.mean(axis=1))
    sc_info: dict = {}
    if scissor_ev:
        if eg_ev is None:
            raise ValueError("scissor requires the original gap eg_ev")
        new = {}
        for k, (a, b) in eps.items():
            r = apply_scissor(E, a, b, scissor_ev, eg_ev, scissor_mode, rescale_matrix_elements)
            new[k] = (r["eps_real"], r["eps_imag"])
            sc_info = {kk: v for kk, v in r.items() if not isinstance(v, np.ndarray)}
        eps = new
        eg_ev = eg_ev + scissor_ev
        if eg_da_ev is not None:
            eg_da_ev = eg_da_ev + scissor_ev
    optics = {k: optical_constants(E, a, b) for k, (a, b) in eps.items()}
    return Material(name or Path(folder).name, calc, rep, E, eps, optics, eg_ev, eg_da_ev, sc_info)
