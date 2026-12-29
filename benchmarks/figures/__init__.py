"""Vector PDF/SVG figure generation package for the TideGraph benchmark report."""

from .data import FIG_DIR, JSON_PATH, ROOT, load_benchmark_data
from .plots import PALETTE, apply_style
from .report import generate_report_figures

__all__ = [
    "FIG_DIR",
    "JSON_PATH",
    "PALETTE",
    "ROOT",
    "apply_style",
    "generate_report_figures",
    "load_benchmark_data",
]
