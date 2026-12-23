from langchain_core.documents import Document

from backend.app.services.chunking_service import ChunkingService
from backend.app.utils.text import jaccard_similarity, normalize_text, tokenize


def test_normalize_collapses_whitespace_but_keeps_paragraphs():
    raw = "Annual   leave\t is 18 days.\r\n\r\n\r\n\nCarry-\nforward is 5 days.  "
    assert normalize_text(raw) == "Annual leave is 18 days.\n\nCarryforward is 5 days."


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("What is the LTA eligibility?") == ["lta", "eligibility"]


def test_jaccard_similarity_bounds():
    assert jaccard_similarity("annual leave policy", "annual leave policy") == 1.0
    assert jaccard_similarity("annual leave", "laptop encryption") == 0.0


def _page(text, page=1):
    return Document(page_content=text, metadata={"page_number": page})


def test_chunks_respect_size_and_keep_metadata():
    paragraphs = "\n\n".join(f"Paragraph {i}. " + "Policy text sentence. " * 20 for i in range(6))
    chunker = ChunkingService(chunk_size=500, chunk_overlap=100)
    chunks = chunker.split([_page(paragraphs, 3)], {"document_id": "doc1", "document_name": "x.pdf"})
    assert len(chunks) > 1
    assert all(len(c.text) <= 500 for c in chunks)
    assert all(c.metadata["page_number"] == 3 and c.metadata["document_name"] == "x.pdf" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunk_ids_are_stable_across_runs():
    chunker = ChunkingService(500, 100)
    pages = [_page("Some text " * 100, 1), _page("Other text " * 100, 2)]
    first = [c.chunk_id for c in chunker.split(pages, {"document_id": "d"})]
    second = [c.chunk_id for c in chunker.split(pages, {"document_id": "d"})]
    assert first == second
    assert first[0].startswith("d:1:")


def test_short_document_yields_single_chunk_and_no_empty_chunks():
    chunker = ChunkingService(1000, 200)
    chunks = chunker.split([_page("Short FAQ answer.", None), _page("   ", None)], {"document_id": "d"})
    assert [c.text for c in chunks] == ["Short FAQ answer."]
    assert chunks[0].metadata["page_number"] == 0  # 0 = page not applicable (e.g. DOCX/MD)


def test_chunks_never_span_pages():
    chunker = ChunkingService(1000, 200)
    chunks = chunker.split([_page("Page one text.", 1), _page("Page two text.", 2)], {"document_id": "d"})
    assert [(c.text, c.metadata["page_number"]) for c in chunks] == [("Page one text.", 1), ("Page two text.", 2)]
