"""Command-line interface for UniSLME."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import __author__, __email__, __version__
from .core.optics import OpticalData, compute_optical_properties
from .core.slme import SLMEResult, calculate_slme
from .core.sweep import run_2d_sweep
from .parsers import get_parser, list_parsers
from .plotting import plot_absorption, plot_jv_curve, plot_slme_vs_thickness

CITATION_BANNER = (
    f"UniSLME v{__version__} | Developed by {__author__} ({__email__})\n"
    "If you use UniSLME in published research, please cite:\n"
    'S. Makhlouf, "UniSLME: A Unified Post-Processing Tool for Photovoltaic\n'
    'Efficiency from First-Principles Calculations" (2026).'
)

BIBTEX_ENTRY = """@software{makhlouf2026unislme,
  author       = {Makhlouf, Sabir},
  title        = {{UniSLME: A Unified Post-Processing Tool for Photovoltaic Efficiency from First-Principles Calculations}},
  year         = {2026},
  version      = {0.1.0},
  email        = {sabir.makhlouf@gmail.com},
  license      = {MIT}
}"""


def print_citation_banner() -> None:
    """Print the UniSLME attribution banner."""
    print()
    print(CITATION_BANNER)


def _parse_thickness_list(
    raw_tokens: Sequence[str],
    unit: str = "um",
) -> list[float]:
    """Parse thickness values or ``start:stop:num`` range into meters."""
    scale = {"um": 1.0e-6, "m": 1.0, "nm": 1.0e-9}[unit.lower()]
    values: list[float] = []
    for tok in raw_tokens:
        if ":" in tok:
            parts = tok.split(":")
            if parts[0].lower() == "log" and len(parts) == 4:
                start, stop, num = float(parts[1]), float(parts[2]), int(parts[3])
                values.extend(np.geomspace(start, stop, num).tolist())
            elif len(parts) == 3:
                start, stop, num = float(parts[0]), float(parts[1]), int(parts[2])
                values.extend(np.linspace(start, stop, num).tolist())
            else:
                raise ValueError(
                    f"Invalid thickness range '{tok}'. Expected start:stop:num or log:start:stop:num."
                )
        else:
            values.append(float(tok))
    return [v * scale for v in values]


def _parse_sweep_spec(spec: str) -> tuple[str, np.ndarray]:
    """Parse ``param:start:stop:num`` or ``param:v1,v2,...`` sweep specification."""
    parts = spec.split(":")
    if len(parts) == 4:
        name, start, stop, num = parts[0], float(parts[1]), float(parts[2]), int(parts[3])
        return name, np.linspace(start, stop, num)
    if len(parts) == 5 and parts[1].lower() == "log":
        name, start, stop, num = parts[0], float(parts[2]), float(parts[3]), int(parts[4])
        return name, np.geomspace(start, stop, num)
    if len(parts) == 2:
        name = parts[0]
        vals = np.asarray([float(v) for v in parts[1].split(",") if v.strip()], dtype=np.float64)
        if vals.size < 1:
            raise ValueError(f"Empty sweep values in '{spec}'.")
        return name, vals
    raise ValueError(
        f"Invalid sweep spec '{spec}'. Use param:start:stop:num or param:v1,v2,..."
    )


def _load_optical_data_from_params(params: dict[str, Any]) -> OpticalData:
    """Invoke the selected parser from PARSER_REGISTRY using normalized parameters."""
    code = str(params["code"]).lower()
    input_path = params.get("input")
    if not input_path:
        raise ValueError("Missing --input optical file path.")

    parser_fn = get_parser(code)
    kwargs: dict[str, Any] = {}
    if params.get("eg") is not None:
        kwargs["eg"] = float(params["eg"])
    if params.get("eg_da") is not None:
        kwargs["eg_da"] = float(params["eg_da"])

    if code == "qe":
        if params.get("epsi"):
            kwargs["epsi_path"] = params["epsi"]
        if params.get("energy_unit"):
            kwargs["energy_unit"] = params["energy_unit"]
    elif code == "generic":
        if params.get("cols"):
            kwargs["cols"] = params["cols"]
        if params.get("energy_unit"):
            kwargs["energy_unit"] = params["energy_unit"]
    elif code == "wien2k":
        if params.get("energy_unit"):
            kwargs["energy_unit"] = params["energy_unit"]
    elif code == "vasp":
        if params.get("block_index") is not None:
            kwargs["block_index"] = int(params["block_index"])

    return parser_fn(input_path, **kwargs)


def _write_results_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "direction",
        "thickness_um",
        "temperature_K",
        "eg_eV",
        "eg_da_eV",
        "fr",
        "slme_percent",
        "jsc_ma_cm2",
        "voc_v",
        "ff_percent",
        "vm_v",
        "jm_ma_cm2",
        "j0_a_m2",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_results_tex(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Photovoltaic performance metrics computed by UniSLME.}",
        r"\label{tab:unislme_results}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Dir. & $L$ ($\mu$m) & $T$ (K) & $E_g$ (eV) & $E_g^{\mathrm{da}}$ (eV) & "
        r"SLME (\%) & $J_{\mathrm{sc}}$ (mA/cm$^2$) & $V_{\mathrm{oc}}$ (V) & FF (\%) \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['direction']} & {r['thickness_um']:.4g} & {r['temperature_K']:.1f} & "
            f"{r['eg_eV']:.3f} & {r['eg_da_eV']:.3f} & "
            f"{r['slme_percent']:.2f} & {r['jsc_ma_cm2']:.2f} & "
            f"{r['voc_v']:.3f} & {r['ff_percent']:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _print_terminal_table(rows: list[dict[str, Any]]) -> None:
    header = (
        f"{'Dir':<6} {'L (um)':>9} {'T (K)':>7} {'Eg (eV)':>8} {'Eg_da':>8} "
        f"{'SLME (%)':>9} {'Jsc (mA/cm2)':>13} {'Voc (V)':>9} {'FF (%)':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['direction']:<6} {r['thickness_um']:>9.4g} {r['temperature_K']:>7.1f} "
            f"{r['eg_eV']:>8.3f} {r['eg_da_eV']:>8.3f} "
            f"{r['slme_percent']:>9.2f} {r['jsc_ma_cm2']:>13.2f} "
            f"{r['voc_v']:>9.3f} {r['ff_percent']:>8.2f}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the UniSLME CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="unislme",
        description=(
            "UniSLME: Unified SLME and Photovoltaic Post-Processor for "
            "WIEN2k, VASP, Quantum ESPRESSO, and Generic DFT codes."
        ),
    )
    parser.add_argument(
        "--cite",
        action="store_true",
        help="Print academic attribution and BibTeX citation, then exit.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"unislme {__version__}",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to JSON configuration file (overridable by CLI flags).",
    )

    # Parser flags
    parser.add_argument(
        "--code",
        type=str,
        default=None,
        choices=list_parsers(),
        help="DFT code/format parser to use.",
    )
    parser.add_argument("--input", type=str, default=None, help="Primary dielectric input file.")
    parser.add_argument("--epsi", type=str, default=None, help="QE epsi_*.dat file path.")
    parser.add_argument(
        "--cols",
        type=str,
        default=None,
        help="Zero-based column indices for generic parser (e.g. 0,1,2 or 0,1,2,3,4,5,6).",
    )
    parser.add_argument(
        "--energy-unit",
        type=str,
        default=None,
        help="Input energy unit (eV, Ry, Ha, or auto).",
    )
    parser.add_argument(
        "--block-index",
        type=int,
        default=None,
        help="VASP <dielectricfunction> block index (default: -1).",
    )

    # Physics & device flags
    parser.add_argument("--eg", type=float, default=None, help="Fundamental band gap (eV).")
    parser.add_argument("--eg-da", type=float, default=None, help="Direct-allowed band gap (eV).")
    parser.add_argument("--scissor", type=float, default=None, help="Rigid scissor shift (eV).")
    parser.add_argument(
        "--direction",
        type=str,
        default=None,
        choices=["iso", "x", "y", "z", "all"],
        help="Crystallographic direction (default: iso).",
    )
    parser.add_argument(
        "--thickness",
        nargs="+",
        default=None,
        help="Absorber thickness list or start:stop:num range (default unit: um).",
    )
    parser.add_argument(
        "--thickness-unit",
        type=str,
        default=None,
        choices=["um", "m", "nm"],
        help="Unit for --thickness values (default: um).",
    )
    parser.add_argument("--temp", type=float, default=None, help="Temperature in K (default: 300.0).")
    parser.add_argument(
        "--back-reflector",
        type=str,
        default=None,
        choices=["ideal", "single_pass"],
        help="Back-reflector geometry (default: ideal).",
    )
    parser.add_argument(
        "--include-reflectivity",
        action="store_true",
        default=None,
        help="Include front-surface reflection loss (1 - R(E)).",
    )
    parser.add_argument(
        "--fr-override",
        type=float,
        default=None,
        help="Override theoretical radiative fraction fr (0 < fr <= 1).",
    )
    parser.add_argument("--rs", type=float, default=None, help="Series resistance (Ohm*cm^2).")
    parser.add_argument("--rsh", type=float, default=None, help="Shunt resistance (Ohm*cm^2).")
    parser.add_argument(
        "--spectrum",
        type=str,
        default=None,
        help="Solar spectrum: 'am15g', 'am0', or path to custom CSV.",
    )

    # 2D sweep flags
    parser.add_argument(
        "--sweep-x",
        type=str,
        default=None,
        help="2D sweep X-axis spec, e.g. thickness_um:0.1:10:20",
    )
    parser.add_argument(
        "--sweep-y",
        type=str,
        default=None,
        help="2D sweep Y-axis spec, e.g. temperature:250:400:16",
    )
    parser.add_argument(
        "--sweep-metric",
        type=str,
        default=None,
        choices=["slme", "jsc", "voc", "ff"],
        help="Metric to map in 2D sweep mode (default: slme).",
    )

    # Output flags
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for CSV, LaTeX, and PNG files (default: .).",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        default=None,
        help="Generate 300 DPI publication PNG plots.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``unislme`` command-line interface."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.cite:
        print(BIBTEX_ENTRY)
        print_citation_banner()
        return 0

    defaults: dict[str, Any] = {
        "code": "generic",
        "input": None,
        "epsi": None,
        "cols": "0,1,2",
        "energy_unit": None,
        "block_index": -1,
        "eg": None,
        "eg_da": None,
        "scissor": 0.0,
        "direction": "iso",
        "thickness": ["1.0"],
        "thickness_unit": "um",
        "temp": 300.0,
        "back_reflector": "ideal",
        "include_reflectivity": False,
        "fr_override": None,
        "rs": 0.0,
        "rsh": float("inf"),
        "spectrum": "am15g",
        "sweep_x": None,
        "sweep_y": None,
        "sweep_metric": "slme",
        "output_dir": ".",
        "plot": False,
    }

    config_data: dict[str, Any] = {}
    if args.config:
        cfg_path = Path(args.config)
        if not cfg_path.is_file():
            parser.error(f"Config file not found: '{cfg_path}'.")
        config_data = json.loads(cfg_path.read_text(encoding="utf-8"))

    params = dict(defaults)
    for k, v in config_data.items():
        norm_k = k.replace("-", "_")
        if norm_k in params:
            params[norm_k] = v

    for k, v in vars(args).items():
        if k in ("cite", "config"):
            continue
        if v is not None:
            params[k] = v

    if not params.get("input"):
        parser.error("Provide --input (or 'input' in --config), or run 'unislme --cite'.")

    # Coerce thickness from config (if list of numbers) or CLI tokens
    raw_thickness = params["thickness"]
    if isinstance(raw_thickness, (int, float)):
        raw_tokens = [str(raw_thickness)]
    elif isinstance(raw_thickness, str):
        raw_tokens = [raw_thickness]
    else:
        raw_tokens = [str(x) for x in raw_thickness]
    thicknesses_m = _parse_thickness_list(raw_tokens, unit=str(params["thickness_unit"]))

    data = _load_optical_data_from_params(params)
    out_dir = Path(str(params["output_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    scissor_ev = float(params["scissor"])
    temp_k = float(params["temp"])
    back_reflector = str(params["back_reflector"])
    include_refl = bool(params["include_reflectivity"])
    fr_override = float(params["fr_override"]) if params["fr_override"] is not None else None
    rs = float(params["rs"])
    rsh = float(params["rsh"])
    spectrum = str(params["spectrum"])

    # If user explicitly supplied --eg/--eg-da alongside --scissor, preserve target gaps
    eg_override = float(params["eg"]) if params.get("eg") is not None else None
    eg_da_override = float(params["eg_da"]) if params.get("eg_da") is not None else eg_override

    # 2D Sweep Mode
    if params.get("sweep_x") or params.get("sweep_y"):
        if not (params.get("sweep_x") and params.get("sweep_y")):
            parser.error("Both --sweep-x and --sweep-y are required for 2D sweep mode.")
        x_name, x_vals = _parse_sweep_spec(str(params["sweep_x"]))
        y_name, y_vals = _parse_sweep_spec(str(params["sweep_y"]))
        direction = "iso" if params["direction"] == "all" else str(params["direction"])
        sweep_res = run_2d_sweep(
            data=data,
            x_name=x_name,
            x_values=x_vals,
            y_name=y_name,
            y_values=y_vals,
            metric=str(params["sweep_metric"]),  # type: ignore[arg-type]
            direction=direction,  # type: ignore[arg-type]
            scissor_ev=scissor_ev,
            shift_gaps=(eg_override is None),
            thickness_m=thicknesses_m[0],
            temperature_k=temp_k,
            back_reflector=back_reflector,  # type: ignore[arg-type]
            include_reflectivity=include_refl,
            fr_override=fr_override,
            rs_ohm_cm2=rs,
            rsh_ohm_cm2=rsh,
            spectrum=spectrum,
            eg_override=eg_override,
            eg_da_override=eg_da_override,
            csv_path=out_dir / "sweep_results.csv",
            plot_path=(out_dir / "sweep_heatmap.png") if params["plot"] else None,
        )
        print(
            f"Completed 2D sweep ({sweep_res.y_name} x {sweep_res.x_name}) "
            f"[{sweep_res.grid.shape[0]} x {sweep_res.grid.shape[1]}]: "
            f"min={np.min(sweep_res.grid):.3f}, max={np.max(sweep_res.grid):.3f} ({sweep_res.metric})"
        )
        print(f"Saved sweep CSV: {out_dir / 'sweep_results.csv'}")
        if params["plot"]:
            print(f"Saved sweep heatmap: {out_dir / 'sweep_heatmap.png'}")
        print_citation_banner()
        return 0

    directions = ["x", "y", "z", "iso"] if params["direction"] == "all" else [str(params["direction"])]

    rows: list[dict[str, Any]] = []
    props_by_dir: dict[str, Any] = {}
    slme_curves_by_dir: dict[str, tuple[list[float], list[float]]] = {}
    jv_results: dict[str, SLMEResult] = {}

    for d in directions:
        props = compute_optical_properties(
            data,
            direction=d,  # type: ignore[arg-type]
            scissor_ev=scissor_ev,
            shift_gaps=(eg_override is None),
        )
        if eg_override is not None:
            props.eg = eg_override
            props.eg_da = max(eg_override, eg_da_override if eg_da_override is not None else eg_override)
        props_by_dir[d] = props

        t_list: list[float] = []
        s_list: list[float] = []
        for idx_t, L_m in enumerate(thicknesses_m):
            res = calculate_slme(
                props,
                thickness_m=L_m,
                temperature_k=temp_k,
                back_reflector=back_reflector,  # type: ignore[arg-type]
                include_reflectivity=include_refl,
                fr_override=fr_override,
                rs_ohm_cm2=rs,
                rsh_ohm_cm2=rsh,
                spectrum=spectrum,
                eg_override=props.eg,
                eg_da_override=props.eg_da,
            )
            t_list.append(L_m)
            s_list.append(res.slme_percent)
            rows.append(
                {
                    "direction": d,
                    "thickness_um": L_m * 1.0e6,
                    "temperature_K": res.temperature_k,
                    "eg_eV": res.eg,
                    "eg_da_eV": res.eg_da,
                    "fr": res.fr,
                    "slme_percent": res.slme_percent,
                    "jsc_ma_cm2": res.jsc_ma_cm2,
                    "voc_v": res.voc_v,
                    "ff_percent": res.ff_percent,
                    "vm_v": res.vm_v,
                    "jm_ma_cm2": res.jm_ma_cm2,
                    "j0_a_m2": res.j0_a_m2,
                }
            )
            if idx_t == len(thicknesses_m) - 1:
                jv_results[d] = res
        slme_curves_by_dir[d] = (t_list, s_list)

    _print_terminal_table(rows)
    _write_results_csv(rows, out_dir / "slme_results.csv")
    _write_results_tex(rows, out_dir / "slme_results.tex")

    if params["plot"]:
        plot_absorption(
            props_by_dir if len(props_by_dir) > 1 else next(iter(props_by_dir.values())),
            output_path=out_dir / "absorption.png",
        )
        plot_slme_vs_thickness(
            slme_curves_by_dir if len(slme_curves_by_dir) > 1 else next(iter(slme_curves_by_dir.values())),
            output_path=out_dir / "slme_vs_thickness.png",
        )
        plot_jv_curve(
            jv_results if len(jv_results) > 1 else next(iter(jv_results.values())),
            output_path=out_dir / "jv_curve.png",
        )

    print_citation_banner()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
