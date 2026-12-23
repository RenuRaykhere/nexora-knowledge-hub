from __future__ import annotations

from typing import Any

import requests

DEFAULT_TIMEOUT = 30
CHAT_TIMEOUT = 300  # local CPU models can be slow on the first question


class ApiError(Exception):
    def __init__(self, message: str, status_code: int | None = None, request_id: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id


class ApiClient:
    """HTTP client for the FastAPI backend. The frontend never touches services or storage directly."""

    def __init__(self, base_url: str, token: str | None = None) -> None:
        self.base_url = base_url.rstrip("/") + "/api/v1"
        self.token = token
        self._session = requests.Session()

    def _request(self, method: str, path: str, *, timeout: float = DEFAULT_TIMEOUT, **kwargs) -> Any:
        headers = kwargs.pop("headers", {})
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            response = self._session.request(method, self.base_url + path, headers=headers, timeout=timeout, **kwargs)
        except requests.ConnectionError as exc:
            raise ApiError("The knowledge service is not reachable. Is the backend running?") from exc
        except requests.Timeout as exc:
            raise ApiError("The request timed out. The language model may still be loading - try again.") from exc

        if response.status_code >= 400:
            try:
                body = response.json()
                detail = body.get("detail", response.text)
                if isinstance(detail, list):
                    detail = "; ".join(f"{d.get('field')}: {d.get('message')}" for d in detail)
                raise ApiError(str(detail), response.status_code, body.get("request_id"))
            except ValueError:
                raise ApiError(response.text or response.reason, response.status_code) from None
        if response.status_code == 204:
            return None
        content_type = response.headers.get("content-type", "")
        return response.json() if "application/json" in content_type else response.content

    # auth
    def login(self, username: str, password: str) -> dict:
        return self._request("POST", "/auth/login", json={"username": username, "password": password})

    def me(self) -> dict:
        return self._request("GET", "/auth/me")

    # chat
    def chat(self, query: str, conversation_id: str | None, strategy: str | None, use_reranker: bool | None,
             departments: list[str] | None = None) -> dict:
        payload = {"query": query, "conversation_id": conversation_id, "strategy": strategy,
                   "use_reranker": use_reranker, "departments": departments or []}
        return self._request("POST", "/chat", json=payload, timeout=CHAT_TIMEOUT)

    def conversations(self) -> list[dict]:
        return self._request("GET", "/conversations")

    def conversation(self, conversation_id: str) -> dict:
        return self._request("GET", f"/conversations/{conversation_id}")

    def delete_conversation(self, conversation_id: str) -> None:
        self._request("DELETE", f"/conversations/{conversation_id}")

    def clear_conversation(self, conversation_id: str) -> None:
        self._request("POST", f"/conversations/{conversation_id}/clear")

    def feedback(self, message_id: int, rating: int) -> None:
        self._request("POST", f"/messages/{message_id}/feedback", json={"rating": rating})

    # documents
    def documents(self) -> list[dict]:
        return self._request("GET", "/documents")

    def download(self, document_id: str) -> bytes:
        return self._request("GET", f"/documents/{document_id}/file")

    def upload(self, filename: str, content: bytes, department: str | None) -> dict:
        data = {"department": department} if department else {}
        return self._request("POST", "/documents/upload", files={"file": (filename, content)}, data=data, timeout=CHAT_TIMEOUT)

    def delete_document(self, document_id: str) -> dict:
        return self._request("DELETE", f"/documents/{document_id}")

    def run_ingestion(self, force: bool = False) -> dict:
        return self._request("POST", "/ingestion/run", params={"force": str(force).lower()}, timeout=CHAT_TIMEOUT)

    # system
    def health(self) -> dict:
        return self._request("GET", "/health", timeout=5)

    def options(self) -> dict:
        return self._request("GET", "/settings/options")

    def metrics(self) -> dict:
        return self._request("GET", "/metrics")

    def diagnostics(self) -> dict:
        return self._request("GET", "/diagnostics", timeout=15)

    def retrieval_test(self, query: str, strategy: str, use_reranker: bool) -> dict:
        return self._request("POST", "/retrieval/test", json={"query": query, "strategy": strategy,
                                                             "use_reranker": use_reranker}, timeout=CHAT_TIMEOUT)

    def evaluation_results(self) -> dict:
        return self._request("GET", "/evaluation/results")
