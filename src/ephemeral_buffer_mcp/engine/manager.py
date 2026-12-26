"""Compose the engine seams behind the public engine API."""

from .captures import CaptureStorageMixin
from .hybrid import HybridSearchMixin
from .lexical import LexicalSearchMixin
from .semantic import SemanticSearchMixin


class EphemeralEngine(
    CaptureStorageMixin,
    LexicalSearchMixin,
    SemanticSearchMixin,
    HybridSearchMixin,
):
    """Compose capture, lexical, semantic, and hybrid search seams."""
