"""Semantic coordinator integration and dense search."""

from typing import (
    Any,
    Callable,
    ContextManager,
    Dict,
    List,
    Optional,
    Tuple,
    cast,
)

from .. import semantic_index
from ..semantic_index import (
    SemanticCaptureLease,
)


from .common import (
    CaptureView,
    _CaptureState,
)


class SemanticSearchMixin:
    def publish_embeddings(
        self, capture: SemanticCaptureLease, embeddings: Any
    ) -> bool:
        """Publish vectors and account deferred storage under the shared lock."""
        capture_state = cast(_CaptureState, capture)
        with self._lock:
            if (
                self._captures.get(capture_state.capture_id) is not capture_state
                and not capture_state.active_readers
            ):
                return False
            if capture_state.embeddings is not None:
                return False
            capture_state.embeddings = embeddings
            capture_state.semantic_index_state = "ready"
            if capture_state.deferred_storage_tracked:
                embedding_bytes = int(embeddings.nbytes)
                self._deferred_storage_bytes += embedding_bytes
                capture_state.deferred_storage_accounted_bytes += embedding_bytes
            return True

    def start_embedding_warmup(self) -> bool:
        """Start asynchronous embedding-model warm-up through the coordinator."""
        return self._semantic_index.start_embedding_warmup()

    def wait_for_embedding_warmup(self, timeout: Optional[float] = None) -> str:
        """Wait for coordinator model warm-up to finish."""
        return self._semantic_index.wait_for_embedding_warmup(timeout)

    def load_embedding_model(self) -> None:
        """Load the configured embedding model through the coordinator."""
        self._semantic_index.load_embedding_model()

    def observe_semantic_indexing(
        self, observer: Callable[[float], None]
    ) -> ContextManager[None]:
        """Observe embedding attempt durations for the lifetime of the context."""
        return self._semantic_index.observe_indexing(observer)

    def shutdown(self, timeout_seconds: float = 10.0) -> Dict[str, Any]:
        """Stop semantic workers using the coordinator's bounded shutdown."""
        return self._semantic_index.shutdown(timeout_seconds)

    def wait_for_semantic_index(
        self, capture: Any, timeout: Optional[float] = None
    ) -> str:
        """Compatibility wrapper accepting a view, ID, or legacy internal state."""
        if isinstance(capture, _CaptureState):
            return self._semantic_index.wait_for_state_index(capture, timeout)
        capture_id = capture.capture_id if isinstance(capture, CaptureView) else capture
        if not isinstance(capture_id, str):
            return "failed"
        return self.wait_for_capture_index(capture_id, timeout)

    def search_semantic(
        self, capture: _CaptureState, query: str, top_k: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Dense vector cosine similarity search over the semantic windows.
        Returns list of (semantic_chunk_id, score).
        """
        if not capture.semantic_chunks:
            return []

        semantic_index._load_semantic_dependencies()
        self._semantic_index.await_semantic_index(capture)
        with self._lock:
            embeddings = capture.embeddings
        if embeddings is None or len(embeddings) == 0:
            return []

        numpy = self._semantic_index.numpy
        query_embed = numpy.array(
            self._semantic_index.embed_query(query), dtype=numpy.float32
        )
        norm = numpy.linalg.norm(query_embed)
        if norm > 0:
            query_embed = query_embed / norm

        similarities = numpy.dot(embeddings, query_embed)
        top_indices = numpy.argsort(similarities)[::-1][:top_k]
        return [
            (int(idx), float(similarities[idx]))
            for idx in top_indices
            if similarities[idx] > 0.0
        ]
