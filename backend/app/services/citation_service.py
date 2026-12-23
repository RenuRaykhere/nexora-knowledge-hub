from __future__ import annotations

import re
from dataclasses import dataclass

from backend.app.models.domain import AssembledContext, Citation, ContextBlock, GroundingReport
from backend.app.services.generation_service import INSUFFICIENT_INFORMATION_MESSAGE
from backend.app.utils.text import tokenize, truncate

# Accepts [1], [1, 3] and variants small models produce such as [L1], [Doc 2], [Document 3].
_MARKER = re.compile(r"\[(?:doc(?:ument)?\s*|l)?(\d+(?:\s*,\s*\d+)*)\]", re.IGNORECASE)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_LIST_ENUMERATOR = re.compile(r"(?m)^\s*\d+[.)]\s+")
_ABSTAIN_PATTERNS = (
    "couldn't find sufficient information",
    "could not find sufficient information",
    "couldn't find any information",
    "could not be found in the available",
    "not contain sufficient information",
)
SUPPORT_OVERLAP_THRESHOLD = 0.5
SNIPPET_CHARS = 280


def is_abstention(answer: str) -> bool:
    normalized = answer.lower().replace("’", "'")
    return any(p in normalized for p in _ABSTAIN_PATTERNS)


def _normalize_number(value: str) -> str:
    return value.replace(",", "").rstrip(".")


@dataclass(slots=True)
class CitationResult:
    answer: str
    citations: list[Citation]
    grounding: GroundingReport
    citations_inferred: bool


class CitationService:
    """Builds citations only from the final context and checks the answer against it.

    - Citation markers that point outside the context are removed (never shown as sources).
    - Numbers in the answer must appear in the cited context.
    - Each sentence must share enough content words with the cited context to count as supported.
    These are lexical checks: they catch fabricated figures and drift, not every possible error.
    """

    def process(self, answer: str, context: AssembledContext) -> CitationResult:
        blocks = {b.index: b for b in context.blocks}
        if is_abstention(answer):
            return CitationResult(
                answer=INSUFFICIENT_INFORMATION_MESSAGE,
                citations=[],
                grounding=GroundingReport(0, [], [], 1.0, True),
                citations_inferred=False,
            )

        cited_order: list[int] = []
        invalid: list[int] = []
        markers_found = 0

        def _replace(match: re.Match) -> str:
            nonlocal markers_found
            valid = []
            for raw in match.group(1).split(","):
                idx = int(raw.strip())
                markers_found += 1
                if idx in blocks:
                    valid.append(idx)
                    if idx not in cited_order:
                        cited_order.append(idx)
                else:
                    invalid.append(idx)
            return "".join(f"[{i}]" for i in valid)

        cleaned = _MARKER.sub(_replace, answer).strip()
        inferred = False
        if not cited_order:
            cited_order = list(blocks)
            inferred = True

        cited_blocks = [blocks[i] for i in cited_order]
        citations = [self._to_citation(b) for b in cited_blocks]
        grounding = self._verify(cleaned, cited_blocks, markers_found, invalid)
        return CitationResult(answer=cleaned, citations=citations, grounding=grounding, citations_inferred=inferred)

    @staticmethod
    def _to_citation(block: ContextBlock) -> Citation:
        return Citation(
            index=block.index,
            document_id=block.document_id,
            document_name=block.document_name,
            page_number=block.page_number,
            chunk_id=block.chunk_id,
            snippet=truncate(block.text, SNIPPET_CHARS),
            rerank_score=block.rerank_score,
        )

    @staticmethod
    def _verify(answer: str, blocks: list[ContextBlock], markers: int, invalid: list[int]) -> GroundingReport:
        context_text = " ".join(b.text for b in blocks)
        context_numbers = {_normalize_number(n) for n in _NUMBER.findall(context_text)}
        answer_without_markers = _LIST_ENUMERATOR.sub("", _MARKER.sub("", answer))
        unsupported_numbers = sorted({
            n for n in (_normalize_number(x) for x in _NUMBER.findall(answer_without_markers))
            if n and n not in context_numbers
        })

        context_tokens = set(tokenize(context_text))
        sentences = [s for s in _SENTENCE_SPLIT.split(answer_without_markers) if len(tokenize(s)) >= 3]
        supported = 0
        for sentence in sentences:
            tokens = set(tokenize(sentence))
            if tokens and len(tokens & context_tokens) / len(tokens) >= SUPPORT_OVERLAP_THRESHOLD:
                supported += 1
        ratio = round(supported / len(sentences), 3) if sentences else 1.0
        passed = not invalid and not unsupported_numbers and ratio >= SUPPORT_OVERLAP_THRESHOLD
        return GroundingReport(
            citation_markers_found=markers,
            invalid_citation_markers=invalid,
            unsupported_numbers=unsupported_numbers,
            sentence_support_ratio=ratio,
            passed=passed,
        )
