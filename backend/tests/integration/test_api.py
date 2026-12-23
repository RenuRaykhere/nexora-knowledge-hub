import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.tests.conftest import ADMIN, EMPLOYEE

API = "/api/v1"


@pytest.fixture
def client(indexed_container, settings):
    app = create_app(settings=settings, container=indexed_container, warm_models=False)
    with TestClient(app) as test_client:
        yield test_client


def _login(client, creds):
    response = client.post(f"{API}/auth/login", json={"username": creds[0], "password": creds[1]})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


@pytest.fixture
def admin(client):
    return _login(client, ADMIN)


@pytest.fixture
def employee(client):
    return _login(client, EMPLOYEE)


def test_health_is_public_and_has_request_id(client):
    response = client.get(f"{API}/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok" and response.json()["indexed_chunks"] > 0
    assert response.headers["X-Request-ID"]


def test_login_rejects_bad_password_and_missing_token(client):
    bad = client.post(f"{API}/auth/login", json={"username": ADMIN[0], "password": "wrong"})
    assert bad.status_code == 401 and bad.json()["error"] == "authentication_failed"
    assert client.post(f"{API}/chat", json={"query": "hi"}).status_code == 401


def test_chat_returns_structured_answer_and_persists_history(client, employee):
    response = client.post(f"{API}/chat", json={"query": "What is the annual leave entitlement?"}, headers=employee)
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) >= {"answer", "sources", "retrieval_metadata", "confidence", "conversation_id", "status"}
    assert body["status"] == "answered" and body["sources"]
    assert body["retrieval_metadata"]["strategy"] == "hybrid"

    conv_id = body["conversation_id"]
    follow = client.post(f"{API}/chat", json={"query": "What about carry-forward?", "conversation_id": conv_id},
                         headers=employee)
    assert follow.status_code == 200
    assert follow.json()["retrieval_metadata"]["query_rewritten"]

    history = client.get(f"{API}/conversations/{conv_id}", headers=employee).json()
    assert [m["role"] for m in history["messages"]] == ["user", "assistant", "user", "assistant"]
    assert client.get(f"{API}/conversations", headers=employee).json()[0]["id"] == conv_id

    rating = client.post(f"{API}/messages/{history['messages'][1]['id']}/feedback", json={"rating": 1}, headers=employee)
    assert rating.status_code == 204

    assert client.post(f"{API}/conversations/{conv_id}/clear", headers=employee).status_code == 204
    assert client.get(f"{API}/conversations/{conv_id}", headers=employee).json()["messages"] == []
    assert client.delete(f"{API}/conversations/{conv_id}", headers=employee).status_code == 204
    assert client.get(f"{API}/conversations/{conv_id}", headers=employee).status_code == 404


def test_users_cannot_read_each_others_conversations(client, employee, admin):
    conv_id = client.post(f"{API}/chat", json={"query": "leave policy"}, headers=employee).json()["conversation_id"]
    assert client.get(f"{API}/conversations/{conv_id}", headers=admin).status_code == 403


def test_chat_validation_errors(client, employee):
    response = client.post(f"{API}/chat", json={"query": "   "}, headers=employee)
    assert response.status_code == 422 and response.json()["error"] == "validation_error"
    response = client.post(f"{API}/chat", json={"query": "x", "strategy": "magic"}, headers=employee)
    assert response.status_code == 422


def test_admin_only_endpoints_reject_employees(client, employee):
    assert client.post(f"{API}/ingestion/run", headers=employee).status_code == 403
    assert client.get(f"{API}/diagnostics", headers=employee).status_code == 403
    files = {"file": ("note.txt", b"hello", "text/plain")}
    assert client.post(f"{API}/documents/upload", files=files, headers=employee).status_code == 403


def test_upload_update_and_delete_document(client, admin, indexed_container, settings):
    content = b"# Parking Policy\n\nFICTIONAL. Employees may park in Basement 2 after 09:00 with a valid sticker.\n"
    created = client.post(f"{API}/documents/upload", headers=admin,
                          files={"file": ("Parking Policy.md", content, "text/markdown")}, data={"department": "Corporate"})
    assert created.status_code == 201, created.text
    assert created.json()["stored_as"] == "General/Parking_Policy.md"
    assert created.json()["ingestion"]["processed"] == 1

    docs = client.get(f"{API}/documents", headers=admin).json()
    doc = next(d for d in docs if d["document_name"] == "Parking_Policy.md")
    first_chunks = doc["chunk_count"]

    updated_content = content.replace(b"Basement 2", b"Basement 3")
    updated = client.post(f"{API}/documents/upload", headers=admin,
                          files={"file": ("Parking Policy.md", updated_content, "text/markdown")})
    assert updated.status_code == 201 and updated.json()["replaced_existing"]
    chunks = [c for c in indexed_container.vector_store.all_chunks() if c.metadata["document_name"] == "Parking_Policy.md"]
    assert len(chunks) == first_chunks
    assert all("Basement 3" in c.text for c in chunks) and not any("Basement 2" in c.text for c in chunks)

    download = client.get(f"{API}/documents/{doc['document_id']}/file", headers=admin)
    assert download.status_code == 200 and b"Basement 3" in download.content

    assert client.delete(f"{API}/documents/{doc['document_id']}", headers=admin).status_code == 200
    assert not (settings.documents_dir / "General" / "Parking_Policy.md").exists()
    assert all(c.metadata["document_name"] != "Parking_Policy.md" for c in indexed_container.vector_store.all_chunks())
    assert client.delete(f"{API}/documents/{doc['document_id']}", headers=admin).status_code == 404


def test_upload_rejects_bad_files(client, admin):
    fake_pdf = client.post(f"{API}/documents/upload", headers=admin, files={"file": ("x.pdf", b"not a pdf", "application/pdf")})
    assert fake_pdf.status_code == 415
    exe = client.post(f"{API}/documents/upload", headers=admin, files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert exe.status_code == 415
    traversal = client.post(f"{API}/documents/upload", headers=admin,
                            files={"file": ("../../escape.txt", b"text", "text/plain")})
    assert traversal.status_code == 201
    assert traversal.json()["stored_as"] == "Uploads/escape.txt"


def test_restricted_documents_hidden_from_employees(client, admin, employee):
    content = b"FICTIONAL. Executive bonus pool for FY26 is confidential board information."
    client.post(f"{API}/documents/upload", headers=admin,
                files={"file": ("Exec_Notes.txt", content, "text/plain")}, data={"department": "Executive Office"})
    employee_docs = {d["document_name"] for d in client.get(f"{API}/documents", headers=employee).json()}
    admin_docs = {d["document_name"] for d in client.get(f"{API}/documents", headers=admin).json()}
    assert "Exec_Notes.txt" in admin_docs and "Exec_Notes.txt" not in employee_docs

    answer = client.post(f"{API}/chat", json={"query": "executive bonus pool board"}, headers=employee).json()
    assert all(s["document_name"] != "Exec_Notes.txt" for s in answer["sources"])
    assert all(c["document_name"] != "Exec_Notes.txt" for c in answer["retrieval_metadata"]["candidates"])


def test_metrics_and_diagnostics(client, admin, employee):
    client.post(f"{API}/chat", json={"query": "What is the LTA policy?"}, headers=employee)
    metrics = client.get(f"{API}/metrics").json()
    assert metrics["queries"]["total"] >= 1 and metrics["indexed_chunks"] > 0
    diag = client.get(f"{API}/diagnostics", headers=admin).json()
    assert diag["bm25"]["ready"] and diag["vector_store"]["chunks"] > 0
    assert "api_key" not in str(diag).lower() and "secret" not in str(diag).lower()


def test_single_user_mode_needs_no_login(settings, sample_docs):
    from backend.app.container import build_container
    from backend.tests.fakes import FakeEmbedder, FakeLLM, FakeReranker

    local_settings = settings.model_copy(update={"auth_enabled": False})
    container = build_container(local_settings, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=FakeLLM())
    container.ingestion.run()
    app = create_app(settings=local_settings, container=container, warm_models=False)
    with TestClient(app) as client:
        assert client.get(f"{API}/settings/options").json()["auth_enabled"] is False
        answer = client.post(f"{API}/chat", json={"query": "What is the annual leave entitlement?"})
        assert answer.status_code == 200 and answer.json()["sources"]
        conv_id = answer.json()["conversation_id"]
        assert client.get(f"{API}/conversations/{conv_id}").status_code == 200
        upload = client.post(f"{API}/documents/upload",
                             files={"file": ("Canteen.md", b"# Canteen\n\nFICTIONAL. The canteen serves lunch 12:00-14:30.",
                                             "text/markdown")})
        assert upload.status_code == 201 and upload.json()["ingestion"]["processed"] == 1
        assert client.get(f"{API}/diagnostics").status_code == 200
