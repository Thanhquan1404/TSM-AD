"""TSM-AD: Tangent-Space Spectral Manifold Anomaly Detector."""

from ._base import BaseDetector
from .model import TSMAD
from .w_matrix import construct_W

__version__ = "0.1.0"
__all__ = ["TSMAD", "BaseDetector", "construct_W", "__version__"]
