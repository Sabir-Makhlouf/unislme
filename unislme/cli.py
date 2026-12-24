"""Command-line interface: ``unislme <wien2k_folder> [options]``."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import BIBTEX, CITATION, __version__


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="unislme", description="WIEN2k-native SLME / detailed-balance PV analysis.")
    p.add_argument("folder", nargs="?", help="WIEN2k folder containing *.epsilon (+ *.scf, *.inop, ...)")
    p.add_argument("--config", help="JSON file with any option below (CLI flags override)")
    p.add_argument("--cite", action="store_true", help="print citation and BibTeX, then exit")
    p.add_argument("--version", action="version", version=f"unislme {__version__}")
    p.add_argument("--eg", type=float, help="fundamental gap Eg [eV] (default: :GAP from *.scf)")
    p.add_argument("--eg-da", type=float, help="direct allowed gap Eg_da [eV] (Yu-Zunger f_r)")
    p.add_argument("--thickness", type=float, nargs="+", default=None, help="thickness(es) in um")
    p.add_argument("--temperature", type=float, default=None, help="cell temperature [K]")
    p.add_argument("--direction", choices=["iso", "xx", "yy", "zz"], default=None)
    p.add_argument("--spectrum", choices=["am15g", "am0"], default=None)
    p.add_argument("--fr", type=float, default=None, help="fr_override (ERE) in (0,1]")
    p.add_argument("--scissor-ev", type=float, default=None, help="scissor shift [eV]")
    p.add_argument("--scissor-mode", choices=["kk", "rigid"], default=None)
    p.add_argument("--subgap-cutoff", choices=["on", "off"], default=None,
                   help="hard truncation alpha(E<Eg)=0 (default on)")
    p.add_argument("--back-reflector", choices=["ideal", "single_pass"], default=None)
    p.add_argument("--rs", type=float, default=None, help="series resistance [Ohm cm^2]")
    p.add_argument("--rsh", type=float, default=None, help="shunt resistance [Ohm cm^2]")
    p.add_argument("--n-id", type=float, default=None, help="diode ideality factor")
    p.add_argument("--plot", help="save a 300 DPI summary PNG to this path")
    p.add_argument("--json", action="store_true", help="print results as JSON")
    return p


DEFAULTS = dict(thickness=[0.5, 1.0, 5.0, 50.0], temperature=300.0, direction="iso", spectrum="am15g",
                fr=None, scissor_ev=0.0, scissor_mode="kk", subgap_cutoff="on", back_reflector="ideal",
                rs=0.0, rsh=float("inf"), n_id=1.0, eg=None, eg_da=None, folder=None, plot=None)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cite:
        print(CITATION)
        print(BIBTEX)
        return 0
    cfg = dict(DEFAULTS)
    if args.config:
        with open(args.config) as f:
            cfg.update({k.replace("-", "_"): v for k, v in json.load(f).items()})
    for k, v in vars(args).items():
        if v is not None and k in cfg:
            cfg[k] = v
    if isinstance(cfg["subgap_cutoff"], bool):
        cfg["subgap_cutoff"] = "on" if cfg["subgap_cutoff"] else "off"
    if not cfg["folder"]:
        print("error: a WIEN2k folder is required (or use --cite)", file=sys.stderr)
        return 2
    from .material import prepare_material
    from .core.slme import calculate_slme

    mat = prepare_material(cfg["folder"], eg_ev=cfg["eg"], eg_da_ev=cfg["eg_da"],
                           scissor_ev=cfg["scissor_ev"] or 0.0, scissor_mode=cfg["scissor_mode"])
    if mat.report.is_metallic_or_drude:
        print("WARNING: metallic/Drude response detected -> SLME is not meaningful:",
              "; ".join(mat.report.metallic_reasons), file=sys.stderr)
    out = {"folder": cfg["folder"], "epsilon": str(mat.calc.files["epsilon"]), "eg_ev": mat.eg_ev,
           "eg_da_ev": mat.eg_da_ev, "validation": mat.report.summary(), "results": []}
    Ls = cfg["thickness"] if isinstance(cfg["thickness"], list) else [cfg["thickness"]]
    slme_vs_L = {}
    for L in Ls:
        r = calculate_slme(mat.energy_ev, mat.alpha(cfg["direction"]), L, cfg["temperature"], mat.eg_ev,
                           mat.eg_da_ev, spectrum=cfg["spectrum"], fr_override=cfg["fr"],
                           subgap_cutoff=cfg["subgap_cutoff"] == "on", back_reflector=cfg["back_reflector"],
                           reflectivity=None, rs_ohm_cm2=cfg["rs"], rsh_ohm_cm2=cfg["rsh"], n_id=cfg["n_id"])
        slme_vs_L[L] = r.slme_percent
        out["results"].append(r.to_dict())
    if args.json:
        print(json.dumps(out, indent=2, default=float))
    else:
        print(f"unislme {__version__} | {out['epsilon']} | Eg={mat.eg_ev} eV, Eg_da={mat.eg_da_ev} eV")
        print(f"validation: {out['validation']}")
        print(f"{'L(um)':>8} {'SLME%':>8} {'eta%':>8} {'Jph':>8} {'Jsc':>8} {'Voc':>7} {'FF':>6} {'fr':>9}")
        for r in out["results"]:
            print(f"{r['thickness_um']:8.3g} {r['slme_percent']:8.3f} {r['efficiency_percent']:8.3f} "
                  f"{r['jph_ma_cm2']:8.3f} {r['jsc_ma_cm2']:8.3f} {r['voc_v']:7.4f} {r['ff']:6.4f} {r['fr']:9.3e}")
    if cfg["plot"]:
        from .plotting import quick_report_plot
        quick_report_plot(mat, slme_vs_L, cfg["plot"])
        print(f"plot saved: {cfg['plot']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
