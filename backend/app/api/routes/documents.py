from dataclasses import asdict

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from backend.app.api.dependencies import current_user, get_container, require_admin
from backend.app.container import Container
from backend.app.core.exceptions import FileTooLargeError, NotFoundError, PermissionDeniedError
from backend.app.core.security import TokenPayload, resolve_within
from backend.app.schemas.api import DocumentSchema, IngestionSummarySchema, UploadResponse
from backend.app.services.chat_service import access_levels_for

router = APIRouter(tags=["documents"])

MEDIA_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain; charset=utf-8",
    "markdown": "text/markdown; charset=utf-8",
}


@router.get("/documents", response_model=list[DocumentSchema])
def list_documents(
    user: TokenPayload = Depends(current_user), container: Container = Depends(get_container)
) -> list[DocumentSchema]:
    records = container.documents.list(access_levels=access_levels_for(user.role))
    return [DocumentSchema(**{k: v for k, v in asdict(r).items() if k != "content_sha256"}) for r in records]


@router.get("/documents/{document_id}/file")
def download_document(
    document_id: str, user: TokenPayload = Depends(current_user), container: Container = Depends(get_container)
) -> FileResponse:
    record = container.documents.get(document_id)
    if record is None:
        raise NotFoundError("Document not found")
    if record.access_level not in access_levels_for(user.role):
        raise PermissionDeniedError("You do not have access to this document")
    path = resolve_within(container.settings.documents_dir, record.source_path)
    if not path.exists():
        raise NotFoundError("Document file is no longer available")
    return FileResponse(path, media_type=MEDIA_TYPES.get(record.file_type), filename=record.document_name)


@router.post("/documents/upload", response_model=UploadResponse, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    department: str | None = Form(default=None),
    _: TokenPayload = Depends(require_admin),
    container: Container = Depends(get_container),
) -> UploadResponse:
    limit = container.settings.max_upload_bytes
    content = await file.read(limit + 1)
    if len(content) > limit:
        raise FileTooLargeError(f"File exceeds the {container.settings.max_upload_size_mb} MB upload limit")
    target, replaced, summary = await run_in_threadpool(
        container.document_service.upload_and_ingest, file.filename or "upload", content, department or None
    )
    return UploadResponse(
        document_name=target.name,
        stored_as=target.relative_to(container.settings.documents_dir.resolve()).as_posix(),
        replaced_existing=replaced,
        ingestion=IngestionSummarySchema(**summary.to_dict()),
    )


@router.delete("/documents/{document_id}")
def delete_document(
    document_id: str, _: TokenPayload = Depends(require_admin), container: Container = Depends(get_container)
) -> dict:
    record = container.ingestion.delete_document(document_id)
    return {"deleted": record.document_id, "document_name": record.document_name}
