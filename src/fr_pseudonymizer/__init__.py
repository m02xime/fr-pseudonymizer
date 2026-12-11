"""GDPR-grade pseudonymization of French text."""

from fr_pseudonymizer.entities import EntityType, Span
from fr_pseudonymizer.pseudonymize import PseudonymizedText, Pseudonymizer

__all__ = ["EntityType", "PseudonymizedText", "Pseudonymizer", "Span"]
__version__ = "0.1.0"
