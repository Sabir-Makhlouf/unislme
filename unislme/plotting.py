"""300-DPI publication-grade plotting helpers."""
from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DPI = 300
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 11,
        "legend.fontsize": 8.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "axes.linewidth": 1.0, "lines.linewidth": 1.6, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "savefig.dpi": DPI, "figure.dpi": 110,
        "mathtext.default": "regular", "legend.frameon": False, "axes.grid": False,
    })


def chem(formula: str) -> str:
    """'CuInSe2 (TB-mBJ)' -> 'CuInSe$_2$ (TB-mBJ)' (digits after letters only)."""
    return re.sub(r"(?<=[A-Za-z\)])(\d+)", r"$_{\1}$", formula)


def panel_label(ax, s: str) -> None:
    ax.text(0.015, 0.975, s, transform=ax.transAxes, fontweight="bold", fontsize=12, va="top", ha="left")


def save(fig, path) -> None:
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_jv(result, label: str = "", ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.plot(result.v_curve, result.j_curve_ma_cm2, label=chem(label))
    ax.set_xlabel("Voltage (V)")
    ax.set_ylabel(r"J (mA cm$^{-2}$)")
    ax.set_ylim(bottom=0)
    return ax


def quick_report_plot(material, results_vs_L: dict, path) -> None:
    """Two-panel figure used by the CLI ``--plot`` option."""
    set_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.5, 3.4))
    E = material.energy_ev
    a.semilogy(E, np.maximum(material.alpha("iso"), 1e-2), color=PALETTE[0])
    if material.eg_ev:
        a.axvline(material.eg_ev, ls="--", color="k", lw=0.9, label=r"$E_g$")
    a.set_xlim(0, 6)
    a.set_ylim(1e2, 1e7)
    a.set_xlabel("Photon energy (eV)")
    a.set_ylabel(r"$\alpha$ (cm$^{-1}$)")
    a.legend()
    Ls = np.array(sorted(results_vs_L))
    b.semilogx(Ls, [results_vs_L[L] for L in Ls], "o-", color=PALETTE[1])
    b.set_xlabel(r"Thickness ($\mu$m)")
    b.set_ylabel("SLME (%)")
    fig.suptitle(chem(material.name))
    panel_label(a, "(a)")
    panel_label(b, "(b)")
    fig.tight_layout()
    save(fig, path)
