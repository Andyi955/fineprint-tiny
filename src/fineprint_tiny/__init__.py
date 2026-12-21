"""FinePrint-Tiny: Sub-500 KB offline neural predatory Terms-of-Service scanner."""

from .data import (
    CLASS_NAMES,
    CLASS_SHORT_NAMES,
    PLAIN_ENGLISH,
    compute_lexglue_metrics,
    load_unfair_tos,
)

__version__ = "0.1.0"
__all__ = [
    "CLASS_NAMES",
    "CLASS_SHORT_NAMES",
    "PLAIN_ENGLISH",
    "compute_lexglue_metrics",
    "load_unfair_tos",
]
