"""Linac beam-data constancy: exact 1D gamma and AERB/IEC beam parameters against the commissioning baseline.

Reads water-tank scans (PTW mcc, IBA OmniPro ASCII, w2CAD, text/CSV), computes profile parameters (AERB un-flat
beam method for FFF beams, AERB/IEC 60976 for flattened photons, AERB for electrons) and depth-dose parameters,
and compares a measurement with its reference by parameter deviations and an exact 1D gamma analysis.

Not a medical device: the results support, and do not replace, the judgement of a qualified medical physicist.
"""

__version__ = "0.1.0.dev0"

from .compare import Comparison, ComparisonOptions, compare, pair_scans  # noqa: E402
from .depthdose import DepthDoseAnalysis, DepthDoseOptions, analyze_depth_dose  # noqa: E402
from .gamma import GammaCriteria, GammaResult, gamma_1d  # noqa: E402
from .model import Curve, FileRead, Modality, Scan, ScanMeta  # noqa: E402
from .profiles import ProfileAnalysis, ProfileOptions, analyze_profile  # noqa: E402
from .readers import read_file, read_text  # noqa: E402


def analyze(scan: Scan, profile_options: ProfileOptions | None = None,
            depth_dose_options: DepthDoseOptions | None = None) -> ProfileAnalysis | DepthDoseAnalysis:
    """Analyse a profile or a depth-dose curve with the protocol that applies to it."""
    if scan.curve.is_profile:
        return analyze_profile(scan, profile_options)
    return analyze_depth_dose(scan, depth_dose_options)


__all__ = [
    "__version__",
    "Curve",
    "FileRead",
    "Modality",
    "Scan",
    "ScanMeta",
    "read_file",
    "read_text",
    "analyze",
    "analyze_profile",
    "ProfileAnalysis",
    "ProfileOptions",
    "analyze_depth_dose",
    "DepthDoseAnalysis",
    "DepthDoseOptions",
    "gamma_1d",
    "GammaCriteria",
    "GammaResult",
    "compare",
    "pair_scans",
    "Comparison",
    "ComparisonOptions",
]
