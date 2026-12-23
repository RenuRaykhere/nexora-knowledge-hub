from dataclasses import asdict

from fastapi import APIRouter, Depends, Response, status

from backend.app.api.dependencies import current_user, get_container
from backend.app.container import Container
from backend.app.core.exceptions import NotFoundError, PermissionDeniedError
from backend.app.core.security import TokenPayload
from backend.app.schemas.api import (
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationSchema,
    FeedbackRequest,
    MessageSchema,
)
from backend.app.services.rag_pipeline import RetrievalOptions
from backend.app.services.vector_store_service import SearchFilters

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    body: ChatRequest,
    user: TokenPayload = Depends(current_user),
    container: Container = Depends(get_container),
) -> ChatResponse:
    defaults = container.pipeline.default_options()
    options = RetrievalOptions(
        strategy=body.strategy or defaults.strategy,
        use_reranker=defaults.use_reranker if body.use_reranker is None else body.use_reranker,
        filters=SearchFilters(departments=body.departments, categories=body.categories),
    )
    conversation_id, message_id, result = container.chat.ask(user, body.query, body.conversation_id, options)
    return ChatResponse(
        conversation_id=conversation_id,
        message_id=message_id,
        answer=result.answer,
        status=result.status.value,
        sources=[asdict(s) for s in result.sources],
        retrieval_metadata=asdict(result.diagnostics),
        grounding=asdict(result.grounding) if result.grounding else None,
        confidence=result.confidence,
    )


@router.get("/conversations", response_model=list[ConversationSchema])
def list_conversations(
    user: TokenPayload = Depends(current_user), container: Container = Depends(get_container)
) -> list[ConversationSchema]:
    return [ConversationSchema(**c) for c in container.conversations.list_for_user(user.user_id)]


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(
    conversation_id: str, user: TokenPayload = Depends(current_user), container: Container = Depends(get_container)
) -> ConversationDetail:
    conversation = container.chat.owned_conversation(conversation_id, user)
    messages = [MessageSchema(**m) for m in container.conversations.messages(conversation_id)]
    return ConversationDetail(**conversation, messages=messages)


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(
    conversation_id: str, user: TokenPayload = Depends(current_user), container: Container = Depends(get_container)
) -> Response:
    container.chat.owned_conversation(conversation_id, user)
    container.conversations.delete(conversation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/conversations/{conversation_id}/clear", status_code=status.HTTP_204_NO_CONTENT)
def clear_conversation(
    conversation_id: str, user: TokenPayload = Depends(current_user), container: Container = Depends(get_container)
) -> Response:
    container.chat.owned_conversation(conversation_id, user)
    container.conversations.clear_messages(conversation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/messages/{message_id}/feedback", status_code=status.HTTP_204_NO_CONTENT)
def feedback(
    message_id: int,
    body: FeedbackRequest,
    user: TokenPayload = Depends(current_user),
    container: Container = Depends(get_container),
) -> Response:
    message = container.conversations.get_message(message_id)
    if message is None or message["role"] != "assistant":
        raise NotFoundError("Message not found")
    if message["user_id"] != user.user_id:
        raise PermissionDeniedError("Cannot rate another user's message")
    container.conversations.save_feedback(message_id, user.user_id, body.rating, body.comment)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
