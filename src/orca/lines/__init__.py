"""Transmission lines of IHP SG13G2: trained model, field solvers and SPICE export."""

from .cross_section import LayerStack, sg13g2
from .model import GAP, LAYERS, MARGIN, STACKUPS, WIDTH, TransmissionLine, width_for

__all__ = [
    "GAP",
    "LAYERS",
    "MARGIN",
    "STACKUPS",
    "WIDTH",
    "LayerStack",
    "TransmissionLine",
    "sg13g2",
    "width_for",
]
