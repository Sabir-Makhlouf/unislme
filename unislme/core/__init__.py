"""Core physics: validation, optics, detailed balance, sweeps."""
from .optics import apply_scissor, kk_real_from_imag, optical_constants  # noqa: F401
from .slme import (  # noqa: F401
    SLMEResult, blackbody_photon_flux, calculate_slme, efficiency_from_absorptivity, load_spectrum,
    sq_limit_analytic, sq_limit_numeric, yu_zunger_fr,
)
from .sweep import sweep_2d, sweep_thickness  # noqa: F401
from .validator import ValidationReport, validate_optical_data  # noqa: F401
