from __future__ import annotations

import logging
import threading

from langchain_core.embeddings import Embeddings

from backend.app.core.exceptions import EmbeddingError, ModelLoadError

logger = logging.getLogger(__name__)


class EmbeddingService(Embeddings):
    """Local Sentence Transformers embeddings.

    Vectors are L2-normalized so cosine similarity equals the dot product (required by BGE models).
    The same model encodes documents and queries; BGE models expect an instruction prefix on short queries.
    """

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32, query_instruction: str = "") -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        self._model = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer

                        logger.info("Loading embedding model", extra={"model": self.model_name})
                        self._model = SentenceTransformer(self.model_name, device=self.device)
                    except Exception as exc:
                        raise ModelLoadError(f"Embedding model '{self.model_name}' could not be loaded: {exc}") from exc
        return self._model

    @property
    def dimension(self) -> int:
        model = self._get_model()
        getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        return int(getter())

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([f"{self.query_instruction}{text}"])[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        try:
            vectors = model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc
        return vectors.tolist()
