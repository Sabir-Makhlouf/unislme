"""Publication-quality 300 DPI plotting utilities for UniSLME."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

if TYPE_CHECKING:
    from .core.optics import OpticalProperties
    from .core.slme import SLMEResult
    from .core.sweep import SweepResult

_PALETTE = [
    "#1f4e78",  # deep navy
    "#c0392b",  # crimson
    "#2e8b57",  # sea green
    "#d97706",  # amber
    "#6c3483",  # plum
    "#0e7490",  # teal
]


def _make_figure(figsize: tuple[float, float] = (6.4, 4.6)) -> tuple[Figure, object]:
    """Create a headless Matplotlib Figure with Agg canvas and clean publication styling."""
    fig = Figure(figsize=figsize, dpi=300)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.tick_params(direction="in", which="both", top=True, right=True, labelsize=10)
    ax.minorticks_on()
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
    return fig, ax


def _save_figure(fig: Figure, output_path: str | Path, dpi: int = 300) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return out


def plot_absorption(
    optical_props: "OpticalProperties" | Mapping[str, "OpticalProperties"],
    output_path: str | Path = "absorption.png",
    energy_range: tuple[float, float] | None = None,
    title: str | None = None,
    dpi: int = 300,
) -> Path:
    """Plot optical absorption coefficient ``alpha`` (in 10^5 cm^-1) vs photon energy (eV)."""
    fig, ax = _make_figure()
    items: list[tuple[str, "OpticalProperties"]]
    if isinstance(optical_props, Mapping):
        items = list(optical_props.items())
    else:
        items = [(optical_props.direction, optical_props)]

    max_alpha_plot = 0.0
    eg_ref = items[0][1].eg
    eg_da_ref = items[0][1].eg_da

    for idx, (label, props) in enumerate(items):
        color = _PALETTE[idx % len(_PALETTE)]
        alpha_1e5 = props.alpha_cm * 1.0e-5
        mask = np.ones_like(props.energy, dtype=bool)
        if energy_range is not None:
            mask = (props.energy >= energy_range[0]) & (props.energy <= energy_range[1])
        ax.plot(props.energy[mask], alpha_1e5[mask], lw=1.8, color=color, label=label)
        if np.any(mask):
            max_alpha_plot = max(max_alpha_plot, float(np.max(alpha_1e5[mask])))

    if eg_ref > 0.0:
        ax.axvline(eg_ref, color="#444444", ls="--", lw=1.1, label=rf"$E_g = {eg_ref:.2f}$ eV")
    if eg_da_ref > eg_ref + 1.0e-4:
        ax.axvline(
            eg_da_ref,
            color="#888888",
            ls=":",
            lw=1.2,
            label=rf"$E_g^{{\mathrm{{da}}}} = {eg_da_ref:.2f}$ eV",
        )

    if energy_range is not None:
        ax.set_xlim(energy_range)
    else:
        upper = max(eg_da_ref + 2.5, 5.0)
        ax.set_xlim(0.0, min(upper, float(np.max(items[0][1].energy))))
    ax.set_ylim(bottom=0.0, top=max(max_alpha_plot * 1.08, 0.5))

    ax.set_xlabel("Photon Energy (eV)", fontsize=11)
    ax.set_ylabel(r"Absorption Coefficient $\alpha$ ($10^5$ cm$^{-1}$)", fontsize=11)
    if title:
        ax.set_title(title, fontsize=12, pad=8)
    ax.grid(True, which="major", alpha=0.25, lw=0.6)
    ax.legend(frameon=True, framealpha=0.92, fontsize=9)
    return _save_figure(fig, output_path, dpi=dpi)


def plot_slme_vs_thickness(
    curves: Mapping[str, tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray]]
    | tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray],
    output_path: str | Path = "slme_vs_thickness.png",
    thickness_in_meters: bool = True,
    title: str | None = None,
    dpi: int = 300,
) -> Path:
    """Plot SLME (%) versus absorber thickness (um), supporting multiple directions/materials."""
    fig, ax = _make_figure()
    if isinstance(curves, Mapping):
        items = list(curves.items())
    else:
        items = [("SLME", curves)]

    all_x: list[float] = []
    for idx, (label, (thickness_vals, slme_vals)) in enumerate(items):
        color = _PALETTE[idx % len(_PALETTE)]
        x_um = np.asarray(thickness_vals, dtype=np.float64)
        if thickness_in_meters:
            x_um = x_um * 1.0e6
        y_slme = np.asarray(slme_vals, dtype=np.float64)
        order = np.argsort(x_um)
        x_um = x_um[order]
        y_slme = y_slme[order]
        all_x.extend(x_um.tolist())
        ax.plot(x_um, y_slme, marker="o", ms=3.5, lw=1.8, color=color, label=label)

    if all_x and min(all_x) > 0.0 and (max(all_x) / min(all_x)) >= 8.0:
        ax.set_xscale("log")

    ax.set_ylim(bottom=0.0)
    ax.set_xlabel(r"Absorber Thickness $L$ ($\mu$m)", fontsize=11)
    ax.set_ylabel("SLME (%)", fontsize=11)
    if title:
        ax.set_title(title, fontsize=12, pad=8)
    ax.grid(True, which="both", alpha=0.25, lw=0.6)
    if len(items) > 1 or items[0][0] != "SLME":
        ax.legend(frameon=True, framealpha=0.92, fontsize=9)
    return _save_figure(fig, output_path, dpi=dpi)


def plot_jv_curve(
    results: "SLMEResult" | Mapping[str, "SLMEResult"],
    output_path: str | Path = "jv_curve.png",
    title: str | None = None,
    dpi: int = 300,
) -> Path:
    """Plot illuminated J-V curve(s) with Maximum Power Point (MPP) marker and summary box."""
    fig, ax = _make_figure()
    if isinstance(results, Mapping):
        items = list(results.items())
    else:
        items = [("Device", results)]

    max_j = 0.0
    max_v = 0.0
    for idx, (label, res) in enumerate(items):
        color = _PALETTE[idx % len(_PALETTE)]
        v_arr, j_arr, _ = res.calculate_jv_curve(n_points=250)
        lbl = f"{label} ({res.slme_percent:.2f}%)" if len(items) > 1 else "J-V Curve"
        ax.plot(v_arr, j_arr, lw=2.0, color=color, label=lbl)
        if res.vm_v > 0.0 or res.jm_ma_cm2 > 0.0:
            ax.plot(
                res.vm_v,
                res.jm_ma_cm2,
                marker="o",
                ms=6.5,
                color=color,
                markeredgecolor="white",
                markeredgewidth=0.9,
                zorder=5,
                label="MPP" if len(items) == 1 else None,
            )
            if len(items) == 1:
                ax.vlines(res.vm_v, 0.0, res.jm_ma_cm2, colors=color, linestyles="--", lw=1.0, alpha=0.7)
                ax.hlines(res.jm_ma_cm2, 0.0, res.vm_v, colors=color, linestyles="--", lw=1.0, alpha=0.7)
        if j_arr.size:
            max_j = max(max_j, float(np.max(j_arr)))
        if v_arr.size:
            max_v = max(max_v, float(np.max(v_arr)))

    if len(items) == 1:
        r0 = items[0][1]
        summary = (
            f"SLME = {r0.slme_percent:.2f} %\n"
            rf"$J_{{\mathrm{{sc}}}}$ = {r0.jsc_ma_cm2:.2f} mA/cm$^2$" + "\n"
            rf"$V_{{\mathrm{{oc}}}}$ = {r0.voc_v:.3f} V" + "\n"
            f"FF = {r0.ff_percent:.2f} %\n"
            rf"$L$ = {r0.thickness_m * 1e6:.2g} $\mu$m, $T$ = {r0.temperature_k:.0f} K"
        )
        ax.text(
            0.05,
            0.08,
            summary,
            transform=ax.transAxes,
            fontsize=8.8,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )

    ax.set_xlim(0.0, max(max_v * 1.05, 0.5))
    ax.set_ylim(0.0, max(max_j * 1.12, 1.0))
    ax.set_xlabel("Voltage $V$ (V)", fontsize=11)
    ax.set_ylabel(r"Current Density $J$ (mA/cm$^2$)", fontsize=11)
    if title:
        ax.set_title(title, fontsize=12, pad=8)
    ax.grid(True, which="major", alpha=0.25, lw=0.6)
    ax.legend(frameon=True, framealpha=0.92, fontsize=9, loc="upper right")
    return _save_figure(fig, output_path, dpi=dpi)


def plot_sweep_heatmap(
    sweep_result: "SweepResult",
    output_path: str | Path = "sweep_heatmap.png",
    title: str | None = None,
    cmap: str = "viridis",
    dpi: int = 300,
) -> Path:
    """Render a 300 DPI 2D contour/heatmap figure from a ``SweepResult``."""
    fig, ax = _make_figure(figsize=(6.8, 4.9))
    x_grid, y_grid = np.meshgrid(sweep_result.x_values, sweep_result.y_values)

    levels = 24
    cf = ax.contourf(x_grid, y_grid, sweep_result.grid, levels=levels, cmap=cmap)
    cs = ax.contour(
        x_grid,
        y_grid,
        sweep_result.grid,
        levels=8,
        colors="white",
        linewidths=0.65,
        alpha=0.75,
    )
    ax.clabel(cs, inline=True, fontsize=7.5, fmt="%.1f")

    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label(sweep_result.metric_label, fontsize=10.5)
    cbar.ax.tick_params(labelsize=9)

    if (
        np.min(sweep_result.x_values) > 0.0
        and (np.max(sweep_result.x_values) / np.min(sweep_result.x_values)) >= 15.0
        and "thickness" in sweep_result.x_name
    ):
        ax.set_xscale("log")
    if (
        np.min(sweep_result.y_values) > 0.0
        and (np.max(sweep_result.y_values) / np.min(sweep_result.y_values)) >= 15.0
        and "thickness" in sweep_result.y_name
    ):
        ax.set_yscale("log")

    ax.set_xlabel(sweep_result.x_label, fontsize=11)
    ax.set_ylabel(sweep_result.y_label, fontsize=11)
    if title:
        ax.set_title(title, fontsize=12, pad=8)
    else:
        ax.set_title(f"{sweep_result.metric_label} Design Space", fontsize=12, pad=8)

    return _save_figure(fig, output_path, dpi=dpi)
