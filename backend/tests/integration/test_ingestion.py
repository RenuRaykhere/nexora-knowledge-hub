from backend.app.core.config import RetrievalStrategy
from backend.app.services.vector_store_service import SearchFilters


def _chunk_ids(container, document_name):
    return sorted(c.chunk_id for c in container.vector_store.all_chunks() if c.metadata["document_name"] == document_name)


def test_initial_ingestion_indexes_all_formats_with_metadata(indexed_container):
    c = indexed_container
    docs = {d.document_name: d for d in c.documents.list()}
    assert len(docs) == 9
    assert all(d.status == "indexed" and d.chunk_count > 0 for d in docs.values())
    assert {d.file_type for d in docs.values()} == {"pdf", "docx", "markdown"}

    leave_chunks = [ch for ch in c.vector_store.all_chunks() if ch.metadata["document_name"] == "Leave_Policy.pdf"]
    meta = leave_chunks[0].metadata
    for key in ("document_id", "document_name", "file_type", "department", "category", "page_number",
                "chunk_id", "ingestion_timestamp", "source_path"):
        assert key in meta
    assert meta["department"] == "Human Resources" and meta["source_path"] == "HR/Leave_Policy.pdf"
    assert {ch.metadata["page_number"] for ch in leave_chunks} == {1, 2, 3, 4, 5}
    assert c.bm25.size == c.vector_store.count()


def test_rerun_skips_unchanged_files(indexed_container):
    c = indexed_container
    calls_before = c.embedder.calls
    summary = c.ingestion.run()
    assert (summary.processed, summary.skipped, summary.failed) == (0, 9, 0)
    assert c.embedder.calls == calls_before  # nothing re-embedded


def test_modified_file_is_reprocessed_without_duplicates(indexed_container, sample_docs):
    c = indexed_container
    faq = sample_docs / "General" / "Company_FAQ.md"
    before_total = c.vector_store.count()
    faq.write_text(faq.read_text(encoding="utf-8") + "\n## New question?\n\nThe cafeteria opens at 08:00.\n",
                   encoding="utf-8")

    summary = c.ingestion.run()
    assert summary.processed == 1 and summary.skipped == 8
    faq_chunks = [ch for ch in c.vector_store.all_chunks() if ch.metadata["document_name"] == "Company_FAQ.md"]
    assert len(faq_chunks) == len({ch.chunk_id for ch in faq_chunks})
    assert any("cafeteria" in ch.text for ch in faq_chunks)
    assert c.vector_store.count() >= before_total
    assert c.bm25.search("cafeteria opens", 3)[0].metadata["document_name"] == "Company_FAQ.md"


def test_deleted_file_is_removed_from_index(indexed_container, sample_docs):
    c = indexed_container
    (sample_docs / "Compliance" / "Code_of_Conduct.pdf").unlink()
    summary = c.ingestion.run()
    assert summary.removed == 1
    assert _chunk_ids(c, "Code_of_Conduct.pdf") == []
    assert all(d.document_name != "Code_of_Conduct.pdf" for d in c.documents.list())
    assert c.bm25.search("gifts hospitality bribery", 5) == [] or all(
        h.document_name != "Code_of_Conduct.pdf" for h in c.bm25.search("gifts hospitality bribery", 5)
    )


def test_duplicate_content_is_not_indexed_twice(indexed_container, sample_docs):
    c = indexed_container
    original = sample_docs / "HR" / "Leave_Policy.pdf"
    (sample_docs / "General" / "Leave_Policy_copy.pdf").write_bytes(original.read_bytes())
    count_before = c.vector_store.count()
    summary = c.ingestion.run()
    outcome = next(d for d in summary.documents if d.document_name == "Leave_Policy_copy.pdf")
    assert outcome.action == "duplicate"
    assert c.vector_store.count() == count_before


def test_corrupted_and_empty_files_are_reported_not_fatal(indexed_container, sample_docs):
    c = indexed_container
    (sample_docs / "General" / "broken.pdf").write_bytes(b"%PDF-1.4 this is not really a pdf")
    (sample_docs / "General" / "empty.txt").write_text("   \n  ", encoding="utf-8")
    summary = c.ingestion.run()
    assert summary.failed == 2
    statuses = {d.document_name: d.status for d in c.documents.list()}
    assert statuses["broken.pdf"] == "failed" and statuses["empty.txt"] == "empty"
    assert statuses["Leave_Policy.pdf"] == "indexed"


def test_index_persists_across_restart(indexed_container, settings):
    from backend.app.container import build_container
    from backend.tests.fakes import FakeEmbedder, FakeLLM, FakeReranker

    count = indexed_container.vector_store.count()
    restarted = build_container(settings, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=FakeLLM())
    assert restarted.vector_store.count() == count
    assert restarted.bm25.size == count
    assert len(restarted.documents.list()) == 9
    hits = restarted.pipeline.search.search("LTA eligibility", RetrievalStrategy.BM25, SearchFilters())
    assert hits.candidates[0].document_name == "Employee_Benefits.pdf"
