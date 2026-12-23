from backend.app.models.domain import Chunk, RetrievedChunk
from backend.app.services.bm25_service import BM25Service
from backend.app.services.context_service import ContextBuilder
from backend.app.services.hybrid_search_service import reciprocal_rank_fusion
from backend.app.services.vector_store_service import SearchFilters


def _hit(chunk_id, **scores):
    return RetrievedChunk(chunk_id=chunk_id, text=f"text {chunk_id}", metadata={"document_name": f"{chunk_id}.pdf"}, **scores)


def test_rrf_scores_follow_formula_and_dedupe():
    semantic = [_hit("a", semantic_score=0.9, semantic_rank=1), _hit("b", semantic_score=0.8, semantic_rank=2)]
    keyword = [_hit("b", bm25_score=7.0, bm25_rank=1), _hit("c", bm25_score=3.0, bm25_rank=2)]
    fused = reciprocal_rank_fusion([semantic, keyword], k=60)

    assert [h.chunk_id for h in fused] == ["b", "a", "c"]
    b = fused[0]
    assert abs(b.fusion_score - (1 / 62 + 1 / 61)) < 1e-6
    # original retriever scores and ranks are preserved
    assert (b.semantic_score, b.semantic_rank, b.bm25_score, b.bm25_rank) == (0.8, 2, 7.0, 1)
    assert len(fused) == 3


def test_rrf_constant_changes_weighting():
    a_first = [[_hit("a"), _hit("b")], [_hit("b"), _hit("c")]]
    low_k = reciprocal_rank_fusion(a_first, k=1)
    assert low_k[0].chunk_id == "b"
    assert abs(low_k[0].fusion_score - (1 / 3 + 1 / 2)) < 1e-6


def _chunk(cid, text, **meta):
    return Chunk(chunk_id=cid, text=text, metadata={"document_name": f"{cid}.pdf", "access_level": "employee", **meta})


def test_bm25_matches_exact_acronyms_and_respects_filters(tmp_path):
    service = BM25Service(tmp_path)
    service.build([
        _chunk("lta", "Leave Travel Allowance (LTA) eligibility: confirmed employees in grade E2 and above."),
        _chunk("leave", "Employees receive 18 days of annual paid leave."),
        _chunk("secret", "LTA board compensation notes.", access_level="admin"),
    ])
    hits = service.search("What is the LTA eligibility?", top_k=5, filters=SearchFilters(access_levels=["employee"]))
    assert [h.chunk_id for h in hits] == ["lta"]
    assert hits[0].bm25_rank == 1 and hits[0].bm25_score > 0


def test_bm25_snapshot_reload(tmp_path):
    class Store:
        def __init__(self, chunks):
            self.chunks = chunks

        def count(self):
            return len(self.chunks)

        def all_chunks(self):
            return self.chunks

    chunks = [_chunk("a", "travel per diem amount"), _chunk("b", "password length rules")]
    BM25Service(tmp_path).build(chunks)
    reloaded = BM25Service(tmp_path)
    assert reloaded.load_or_rebuild(Store(chunks)) == "snapshot"
    assert reloaded.search("per diem", 3)[0].chunk_id == "a"
    # corpus changed size -> rebuild from the store
    assert BM25Service(tmp_path).load_or_rebuild(Store(chunks[:1])) == "rebuilt"


def test_context_builder_dedupes_and_respects_limits():
    text = "Employees can carry forward up to 5 unused annual leave days into the next calendar year."
    ranked = [
        RetrievedChunk("c1", text, {"document_name": "Leave.pdf", "page_number": 3, "document_id": "d1"}, rerank_score=5.0),
        RetrievedChunk("c2", text + " ", {"document_name": "Copy.pdf", "document_id": "d2"}, rerank_score=4.0),
        RetrievedChunk("c3", "Sick leave is 10 days per year.", {"document_name": "Leave.pdf", "page_number": 4}, rerank_score=3.0),
        RetrievedChunk("c4", "Bereavement leave is 3 days.", {"document_name": "Leave.pdf", "page_number": 4}, rerank_score=2.0),
    ]
    context = ContextBuilder(max_chunks=2, max_tokens=1000, dedup_threshold=0.85).build(ranked)
    assert [b.chunk_id for b in context.blocks] == ["c1", "c3"]
    assert context.dropped_duplicates == 1
    assert context.blocks[0].page_number == 3 and context.blocks[0].index == 1
    rendered = context.render()
    assert '<document index="1" source="Leave.pdf, page 3">' in rendered


def test_context_builder_token_budget():
    long_text = "word " * 400  # ~500 tokens
    ranked = [RetrievedChunk(f"c{i}", long_text + str(i), {"document_name": "a"}) for i in range(5)]
    context = ContextBuilder(max_chunks=5, max_tokens=1100, dedup_threshold=1.01).build(ranked)
    assert len(context.blocks) == 2
    assert context.dropped_for_budget == 3


def test_passage_windows_overlap_and_cover_text():
    from backend.app.services.reranking_service import passage_windows

    text = " ".join(f"Sentence number {i} talks about policy item {i}." for i in range(12))
    windows = passage_windows(text, 120)
    assert len(windows) > 1 and all(len(w) <= 160 for w in windows)
    assert "Sentence number 0" in windows[0] and "Sentence number 11" in windows[-1]
    first_last = windows[0].split(". ")[-1]
    assert first_last.rstrip(".") in windows[1]  # consecutive windows share a sentence
    assert passage_windows("Short text.", 400) == ["Short text."]
    assert passage_windows(text, 0) == [text]
