from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import re
import secrets
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

import jwt

from backend.app.core.exceptions import AuthenticationError, FileTooLargeError, UnsupportedFileError
from backend.app.models.domain import Role

logger = logging.getLogger(__name__)

# scrypt parameters: N=2^14, r=8, p=1 (OWASP minimum recommendation for scrypt)
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P, _KEY_LEN = 2**14, 8, 1, 32


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_KEY_LEN)
    return "scrypt${}${}${}${}${}".format(
        _SCRYPT_N, _SCRYPT_R, _SCRYPT_P, base64.b64encode(salt).decode(), base64.b64encode(derived).decode()
    )


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, n, r, p, salt_b64, hash_b64 = encoded.split("$")
        if algorithm != "scrypt":
            return False
        expected = base64.b64decode(hash_b64)
        derived = hashlib.scrypt(
            password.encode("utf-8"), salt=base64.b64decode(salt_b64), n=int(n), r=int(r), p=int(p), dklen=len(expected)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(derived, expected)


@dataclass(frozen=True, slots=True)
class TokenPayload:
    user_id: int
    username: str
    role: Role


class TokenService:
    def __init__(self, secret_key: str, algorithm: str, expire_minutes: int) -> None:
        if not secret_key:
            secret_key = secrets.token_urlsafe(48)
            logger.warning("JWT_SECRET_KEY is not set; using an ephemeral key. Sessions will not survive a restart.")
        elif len(secret_key) < 32:
            raise ValueError("JWT_SECRET_KEY must be at least 32 characters")
        self._secret = secret_key
        self.algorithm = algorithm
        self.expire_minutes = expire_minutes

    def create(self, user_id: int, username: str, role: Role) -> tuple[str, datetime]:
        expires = datetime.now(timezone.utc) + timedelta(minutes=self.expire_minutes)
        token = jwt.encode(
            {"sub": str(user_id), "username": username, "role": role.value, "exp": expires, "iat": datetime.now(timezone.utc)},
            self._secret,
            algorithm=self.algorithm,
        )
        return token, expires

    def decode(self, token: str) -> TokenPayload:
        try:
            data = jwt.decode(token, self._secret, algorithms=[self.algorithm], options={"require": ["exp", "sub"]})
            return TokenPayload(user_id=int(data["sub"]), username=data["username"], role=Role(data["role"]))
        except (jwt.PyJWTError, KeyError, ValueError) as exc:
            raise AuthenticationError("Invalid or expired token") from exc


# ---------------------------------------------------------------- file uploads

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def safe_filename(original: str) -> str:
    """Reduce an uploaded name to a safe basename. Keeping the readable name lets a re-upload replace the
    previous version of the same document (and keeps citations meaningful)."""
    name = Path(original.replace("\\", "/")).name
    stem, suffix = Path(name).stem, Path(name).suffix.lower()
    stem = _SAFE_NAME.sub("_", stem).strip("._-")[:100]
    if not stem:
        stem = f"upload_{secrets.token_hex(4)}"
    return f"{stem}{suffix}"


def resolve_within(base_dir: Path, *parts: str) -> Path:
    base = base_dir.resolve()
    target = base.joinpath(*parts).resolve()
    if not target.is_relative_to(base):
        raise UnsupportedFileError("Path escapes the documents directory")
    return target


def validate_upload(filename: str, content: bytes, allowed_extensions: tuple[str, ...], max_bytes: int) -> str:
    """Check extension, size and file signature. Returns the normalized extension."""
    suffix = Path(filename).suffix.lower()
    if suffix not in allowed_extensions:
        raise UnsupportedFileError(f"File type '{suffix or 'none'}' is not allowed. Allowed: {', '.join(allowed_extensions)}")
    if len(content) == 0:
        raise UnsupportedFileError("Uploaded file is empty")
    if len(content) > max_bytes:
        raise FileTooLargeError(f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit")

    if suffix == ".pdf":
        if not content.startswith(b"%PDF-"):
            raise UnsupportedFileError("File content is not a valid PDF")
    elif suffix == ".docx":
        if not content.startswith(b"PK"):
            raise UnsupportedFileError("File content is not a valid DOCX")
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                if "word/document.xml" not in archive.namelist():
                    raise UnsupportedFileError("File content is not a valid DOCX")
        except zipfile.BadZipFile as exc:
            raise UnsupportedFileError("File content is not a valid DOCX") from exc
    else:
        if b"\x00" in content[:8192]:
            raise UnsupportedFileError("Text files must not contain binary data")
        try:
            content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise UnsupportedFileError("Text files must be UTF-8 encoded") from exc
    return suffix
