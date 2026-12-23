class KnowledgeAssistantError(Exception):
    """Base class for application errors that map to a clean API response."""

    status_code = 500
    error_code = "internal_error"


class DocumentLoadError(KnowledgeAssistantError):
    status_code = 422
    error_code = "document_load_failed"


class EmptyDocumentError(DocumentLoadError):
    error_code = "document_empty"


class UnsupportedFileError(KnowledgeAssistantError):
    status_code = 415
    error_code = "unsupported_file"


class FileTooLargeError(KnowledgeAssistantError):
    status_code = 413
    error_code = "file_too_large"


class EmbeddingError(KnowledgeAssistantError):
    status_code = 503
    error_code = "embedding_failed"


class ModelLoadError(KnowledgeAssistantError):
    status_code = 503
    error_code = "model_unavailable"


class VectorStoreError(KnowledgeAssistantError):
    status_code = 503
    error_code = "vector_store_error"


class LLMUnavailableError(KnowledgeAssistantError):
    status_code = 503
    error_code = "llm_unavailable"


class NotFoundError(KnowledgeAssistantError):
    status_code = 404
    error_code = "not_found"


class AuthenticationError(KnowledgeAssistantError):
    status_code = 401
    error_code = "authentication_failed"


class PermissionDeniedError(KnowledgeAssistantError):
    status_code = 403
    error_code = "permission_denied"


class IngestionInProgressError(KnowledgeAssistantError):
    status_code = 409
    error_code = "ingestion_in_progress"
