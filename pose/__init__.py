"""Geometry-aware attention for the UDAPose Swin backbone."""

from .geometry_attention import GeometryWindowPrior, apply_geometry_to_logits

__all__ = ["GeometryWindowPrior", "apply_geometry_to_logits"]
