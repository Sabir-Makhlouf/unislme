"""2D parameter sweep engine for SLME sensitivity and design-space mapping."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from .optics import DirectionType, OpticalData, compute_optical_properties
from .slme import BackReflectorType, SpectrumType, calculate_slme

MetricType = Literal["slme", "jsc", "voc", "ff"]

_METRIC_ALIASES: dict[str, tuple[str, str]] = {
    "slme": ("slme_percent", "SLME (%)"),
    "slme_percent": ("slme_percent", "SLME (%)"),
    "jsc": ("jsc_ma_cm2", r"$J_{\mathrm{sc}}$ (mA/cm$^2$)"),
    "jsc_ma_cm2": ("jsc_ma_cm2", r"$J_{\mathrm{sc}}$ (mA/cm$^2$)"),
    "voc": ("voc_v", r"$V_{\mathrm{oc}}$ (V)"),
    "voc_v": ("voc_v", r"$V_{\mathrm{oc}}$ (V)"),
    "ff": ("ff_percent", "FF (%)"),
    "ff_percent": ("ff_percent", "FF (%)"),
}

_PARAM_ALIASES: dict[str, str] = {
    "thickness": "thickness_m",
    "thickness_m": "thickness_m",
    "thickness_um": "thickness_um",
    "temp": "temperature_k",
    "temperature": "temperature_k",
    "temperature_k": "temperature_k",
    "scissor": "scissor_ev",
    "scissor_ev": "scissor_ev",
    "eg": "eg_override",
    "eg_override": "eg_override",
    "eg_da": "eg_da_override",
    "eg_da_override": "eg_da_override",
    "fr": "fr_override",
    "fr_override": "fr_override",
    "rs": "rs_ohm_cm2",
    "rs_ohm_cm2": "rs_ohm_cm2",
    "rsh": "rsh_ohm_cm2",
    "rsh_ohm_cm2": "rsh_ohm_cm2",
}

_PARAM_LABELS: dict[str, str] = {
    "thickness_m": "Thickness (m)",
    "thickness_um": r"Thickness ($\mu$m)",
    "temperature_k": "Temperature (K)",
    "scissor_ev": "Scissor Shift (eV)",
    "eg_override": r"$E_g$ (eV)",
    "eg_da_override": r"$E_g^{\mathrm{da}}$ (eV)",
    "fr_override": r"$f_r$",
    "rs_ohm_cm2": r"$R_s$ ($\Omega\cdot\mathrm{cm}^2$)",
    "rsh_ohm_cm2": r"$R_{\mathrm{sh}}$ ($\Omega\cdot\mathrm{cm}^2$)",
}


@dataclass
class SweepResult:
    """Result container for a 2D SLME parameter sweep."""

    x_name: str
    y_name: str
    x_values: np.ndarray
    y_values: np.ndarray
    metric: str
    metric_label: str
    grid: np.ndarray

    @property
    def x_label(self) -> str:
        return _PARAM_LABELS.get(self.x_name, self.x_name)

    @property
    def y_label(self) -> str:
        return _PARAM_LABELS.get(self.y_name, self.y_name)

    def to_csv(self, output_path: str | Path) -> Path:
        """Export the 2D sweep grid to a CSV file (first row: y\\x header + x values)."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow([f"{self.y_name}\\{self.x_name}"] + [f"{v:.8g}" for v in self.x_values])
            for j, y_val in enumerate(self.y_values):
                writer.writerow([f"{y_val:.8g}"] + [f"{val:.6f}" for val in self.grid[j, :]])
        return out

    def to_plot(self, output_path: str | Path, title: str | None = None) -> Path:
        """Render and save a 300 DPI contour/heatmap plot of the 2D sweep."""
        from ..plotting import plot_sweep_heatmap

        return plot_sweep_heatmap(self, output_path=output_path, title=title)


def _canonical_param(name: str) -> str:
    key = name.strip().lower()
    if key not in _PARAM_ALIASES:
        supported = sorted(set(_PARAM_ALIASES.keys()))
        raise ValueError(f"Unsupported sweep parameter '{name}'. Supported: {supported}")
    return _PARAM_ALIASES[key]


def run_2d_sweep(
    data: OpticalData,
    x_name: str,
    x_values: Sequence[float] | np.ndarray,
    y_name: str,
    y_values: Sequence[float] | np.ndarray,
    metric: MetricType = "slme",
    direction: DirectionType = "iso",
    scissor_ev: float = 0.0,
    shift_gaps: bool = True,
    thickness_m: float = 1.0e-6,
    temperature_k: float = 300.0,
    back_reflector: BackReflectorType = "ideal",
    include_reflectivity: bool = False,
    fr_override: float | None = None,
    rs_ohm_cm2: float = 0.0,
    rsh_ohm_cm2: float = float("inf"),
    spectrum: SpectrumType = "am15g",
    eg_override: float | None = None,
    eg_da_override: float | None = None,
    csv_path: str | Path | None = None,
    plot_path: str | Path | None = None,
    title: str | None = None,
) -> SweepResult:
    """Map SLME, Jsc, Voc, or FF across any two physical/device parameters.

    Parameters
    ----------
    data : OpticalData
        Input optical dielectric dataset.
    x_name, y_name : str
        Names of parameters to sweep along the X and Y axes (e.g. ``'thickness'``,
        ``'thickness_um'``, ``'temperature'``, ``'scissor'``, ``'eg'``, ``'eg_da'``,
        ``'fr_override'``, ``'rs'``, ``'rsh'``).
    x_values, y_values : sequence of float
        1D grids for X and Y sweep parameters.
    metric : {'slme', 'jsc', 'voc', 'ff'}, default 'slme'
        Output figure of merit to record in the 2D grid.
    csv_path : Path or str, optional
        If provided, write the 2D sweep grid to CSV.
    plot_path : Path or str, optional
        If provided, save a 300 DPI contour/heatmap plot.
    """
    cx = _canonical_param(x_name)
    cy = _canonical_param(y_name)
    if cx == cy:
        raise ValueError(f"Sweep axes x_name and y_name must differ, both resolved to '{cx}'.")

    m_key = metric.strip().lower()
    if m_key not in _METRIC_ALIASES:
        raise ValueError(f"Unsupported metric '{metric}'. Expected one of 'slme', 'jsc', 'voc', 'ff'.")
    attr_name, metric_label = _METRIC_ALIASES[m_key]

    x_arr = np.asarray(x_values, dtype=np.float64)
    y_arr = np.asarray(y_values, dtype=np.float64)
    if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.size < 1 or y_arr.size < 1:
        raise ValueError("x_values and y_values must be non-empty 1D sequences.")

    base_params: dict[str, object] = {
        "thickness_m": float(thickness_m),
        "temperature_k": float(temperature_k),
        "scissor_ev": float(scissor_ev),
        "shift_gaps": bool(shift_gaps),
        "back_reflector": back_reflector,
        "include_reflectivity": bool(include_reflectivity),
        "fr_override": fr_override,
        "rs_ohm_cm2": float(rs_ohm_cm2),
        "rsh_ohm_cm2": float(rsh_ohm_cm2),
        "spectrum": spectrum,
        "eg_override": eg_override,
        "eg_da_override": eg_da_override,
    }

    needs_optics_recompute = cx in {"scissor_ev"} or cy in {"scissor_ev"}
    cached_props = None
    if not needs_optics_recompute:
        cached_props = compute_optical_properties(
            data, direction=direction, scissor_ev=float(scissor_ev), shift_gaps=shift_gaps
        )

    grid = np.empty((y_arr.size, x_arr.size), dtype=np.float64)
    for j, y_val in enumerate(y_arr):
        for i, x_val in enumerate(x_arr):
            params = dict(base_params)
            for pname, pval in ((cx, float(x_val)), (cy, float(y_val))):
                if pname == "thickness_um":
                    params["thickness_m"] = pval * 1.0e-6
                else:
                    params[pname] = pval

            source = data if needs_optics_recompute else cached_props
            res = calculate_slme(
                source,
                direction=direction,
                **params,  # type: ignore[arg-type]
            )
            grid[j, i] = float(getattr(res, attr_name))

    sweep_res = SweepResult(
        x_name=cx,
        y_name=cy,
        x_values=x_arr,
        y_values=y_arr,
        metric=m_key,
        metric_label=metric_label,
        grid=grid,
    )

    if csv_path is not None:
        sweep_res.to_csv(csv_path)
    if plot_path is not None:
        sweep_res.to_plot(plot_path, title=title)

    return sweep_res
