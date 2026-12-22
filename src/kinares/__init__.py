"""KinaRes: resolution-aware analysis of kinase activity inference."""
from .core import (
    ResolutionResult,
    calculate_resolution,
    observations_from_matrix,
    observations_from_sites,
    signature_matrix,
)
from .design import DesignResult, greedy_e_optimal_design
from .modes import InformationSpectrumResult, information_spectrum, project_activity_modes

__version__ = "0.1.0"
__all__ = [
    "DesignResult",
    "InformationSpectrumResult",
    "ResolutionResult",
    "calculate_resolution",
    "greedy_e_optimal_design",
    "information_spectrum",
    "observations_from_matrix",
    "observations_from_sites",
    "project_activity_modes",
    "signature_matrix",
    "__version__",
]
