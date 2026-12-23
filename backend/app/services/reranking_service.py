from __future__ import annotations

import logging
import re
import threading

from backend.app.core.exceptions import ModelLoadError
from backend.app.models.domain import RetrievedChunk

logger = logging.getLogger(__name__)

_SENTENCE_END = re.compile(r"(?<=[.!?:])\s+")


def passage_windows(text: str, window_chars: int) -> list[str]:
    """Split a chunk into overlapping sentence windows of roughly `window_chars` characters.

    Consecutive windows share one sentence so an answer that straddles a boundary is still scored together.
    """
    if window_chars <= 0 or len(text) <= window_chars:
        return [text]
    sentences = [s.strip() for s in _SENTENCE_END.split(text.replace("\n", " ")) if s.strip()]
    windows: list[str] = []
    start = 0
    while start < len(sentences):
        end, length = start, 0
        while end < len(sentences) and (end == start or length + len(sentences[end]) <= window_chars):
            length += len(sentences[end]) + 1
            end += 1
        windows.append(" ".join(sentences[start:end]))
        if end >= len(sentences):
            break
        start = max(start + 1, end - 1)
    return windows or [text]


class CrossEncoderReranker:
    """Scores (query, passage) pairs jointly with a cross-encoder and reorders candidates.

    This is a separate stage from bi-encoder similarity: the cross-encoder reads query and passage together,
    so its scores (raw logits for ms-marco models) are on a different scale from cosine similarity.

    MS MARCO cross-encoders are trained on short passages; a 1000-character chunk that covers several sub-topics
    gets a diluted score. With `window_chars > 0` each chunk is scored as the maximum over overlapping sentence
    windows (MaxP, Dai & Callan 2019), so the chunk is judged by the part that actually answers the query.
    """

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32, window_chars: int = 400) -> None:
        self.window_chars = window_chars
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._load_error: str | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import CrossEncoder

                        logger.info("Loading cross-encoder", extra={"model": self.model_name})
                        self._model = CrossEncoder(self.model_name, device=self.device)
                        self._load_error = None
                    except Exception as exc:
                        self._load_error = str(exc)
                        raise ModelLoadError(f"Reranker '{self.model_name}' could not be loaded: {exc}") from exc
        return self._model

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        model = self._get_model()
        scores = model.predict([(query, p) for p in passages], batch_size=self.batch_size, show_progress_bar=False)
        return [float(s) for s in scores]

    def score_chunks(self, query: str, texts: list[str]) -> list[float]:
        windows_per_chunk = [passage_windows(t, self.window_chars) for t in texts]
        flat = [w for windows in windows_per_chunk for w in windows]
        flat_scores = self.score(query, flat)
        scores, offset = [], 0
        for windows in windows_per_chunk:
            scores.append(max(flat_scores[offset:offset + len(windows)]))
            offset += len(windows)
        return scores

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_n: int | None = None) -> list[RetrievedChunk]:
        scores = self.score_chunks(query, [c.text for c in candidates])
        for candidate, score in zip(candidates, scores):
            candidate.rerank_score = round(score, 4)
        ranked = sorted(candidates, key=lambda c: c.rerank_score if c.rerank_score is not None else float("-inf"), reverse=True)
        return ranked[:top_n] if top_n else ranked
