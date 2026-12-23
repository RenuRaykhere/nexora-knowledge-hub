import io
import zipfile
from pathlib import Path

import pytest

from backend.app.core.exceptions import AuthenticationError, FileTooLargeError, UnsupportedFileError
from backend.app.core.security import (
    TokenService,
    hash_password,
    resolve_within,
    safe_filename,
    validate_upload,
    verify_password,
)
from backend.app.models.domain import Role
from backend.app.services.metadata_service import MetadataResolver
from backend.app.utils.hashing import document_id_for

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ALLOWED = (".pdf", ".docx", ".txt", ".md")


def test_password_hash_roundtrip_and_salt():
    encoded = hash_password("correct horse battery")
    assert encoded.startswith("scrypt$") and "correct" not in encoded
    assert verify_password("correct horse battery", encoded)
    assert not verify_password("wrong", encoded)
    assert hash_password("same") != hash_password("same")
    assert not verify_password("x", "garbage")


def test_tokens_roundtrip_and_reject_tampering():
    service = TokenService("k" * 40, "HS256", 5)
    token, _ = service.create(7, "alice", Role.ADMIN)
    payload = service.decode(token)
    assert (payload.user_id, payload.username, payload.role) == (7, "alice", Role.ADMIN)
    with pytest.raises(AuthenticationError):
        TokenService("z" * 40, "HS256", 5).decode(token)
    with pytest.raises(AuthenticationError):
        service.decode(token + "x")


def test_expired_token_rejected():
    service = TokenService("k" * 40, "HS256", -1)
    token, _ = service.create(1, "bob", Role.EMPLOYEE)
    with pytest.raises(AuthenticationError):
        service.decode(token)


def test_short_secret_rejected():
    with pytest.raises(ValueError):
        TokenService("short", "HS256", 5)


@pytest.mark.parametrize("name,expected", [
    ("../../etc/passwd.txt", "passwd.txt"),
    ("..\\..\\windows\\evil.pdf", "evil.pdf"),
    ("Leave Policy (v2).PDF", "Leave_Policy_v2.pdf"),
    ("....pdf", None),
])
def test_safe_filename(name, expected):
    result = safe_filename(name)
    assert "/" not in result and "\\" not in result and ".." not in result.replace("...", "")
    if expected:
        assert result == expected
    else:
        assert result.startswith("upload_") and result.endswith(".pdf")


def test_resolve_within_blocks_traversal(tmp_path):
    assert resolve_within(tmp_path, "HR", "a.pdf") == (tmp_path / "HR" / "a.pdf").resolve()
    with pytest.raises(UnsupportedFileError):
        resolve_within(tmp_path, "..", "outside.pdf")


def _docx_bytes():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", "<w:document/>")
    return buffer.getvalue()


def test_validate_upload_checks_signatures_and_size():
    assert validate_upload("a.pdf", b"%PDF-1.7 ...", ALLOWED, 1000) == ".pdf"
    assert validate_upload("a.docx", _docx_bytes(), ALLOWED, 10_000) == ".docx"
    assert validate_upload("a.md", "# Title".encode(), ALLOWED, 1000) == ".md"
    with pytest.raises(UnsupportedFileError):
        validate_upload("a.exe", b"MZ", ALLOWED, 1000)
    with pytest.raises(UnsupportedFileError):
        validate_upload("fake.pdf", b"<html>", ALLOWED, 1000)
    with pytest.raises(UnsupportedFileError):
        validate_upload("fake.docx", b"PK\x03\x04notazip", ALLOWED, 1000)
    with pytest.raises(UnsupportedFileError):
        validate_upload("bin.txt", b"abc\x00def", ALLOWED, 1000)
    with pytest.raises(FileTooLargeError):
        validate_upload("big.txt", b"a" * 2000, ALLOWED, 1000)


def test_metadata_resolver_uses_folder_and_filename():
    resolver = MetadataResolver(PROJECT_ROOT / "config" / "metadata_mapping.json")
    meta = resolver.resolve("HR/Leave_Policy.pdf")
    assert (meta.department, meta.category, meta.access_level) == ("Human Resources", "Leave & Attendance", "employee")
    assert resolver.resolve("Restricted/Board_Notes.pdf").access_level == "admin"
    unknown = resolver.resolve("Misc/Random_Notes.txt")
    assert unknown.department is None and unknown.category is None  # not guessed
    assert resolver.folder_for_department("Finance") == "Finance"


def test_document_id_is_stable_and_path_based():
    assert document_id_for("HR/Leave_Policy.pdf") == document_id_for("hr\\leave_policy.pdf")
    assert document_id_for("HR/Leave_Policy.pdf") != document_id_for("Finance/Leave_Policy.pdf")
