"""Core physics engine for UniSLME."""

from .optics import (
    DirectionType,
    OpticalData,
    OpticalProperties,
    compute_optical_constants,
    compute_optical_properties,
    select_dielectric_components,
)
from .slme import BackReflectorType, SLMEResult, SpectrumType, calculate_slme, load_spectrum
from .sweep import MetricType, SweepResult, run_2d_sweep
from .validator import validate_optical_data

__all__ = [
    "BackReflectorType",
    "DirectionType",
    "MetricType",
    "OpticalData",
    "OpticalProperties",
    "SLMEResult",
    "SpectrumType",
    "SweepResult",
    "calculate_slme",
    "compute_optical_constants",
    "compute_optical_properties",
    "load_spectrum",
    "run_2d_sweep",
    "select_dielectric_components",
    "validate_optical_data",
]
