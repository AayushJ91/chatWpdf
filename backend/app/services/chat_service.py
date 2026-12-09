from app.schemas import ChatMessage, ChatRequest, ChatResponse
from app.storage import document_store, chat_store
from app.services import rag_service


def _ensure_document_exists(document_id: str) -> None:
    if document_store.get_document(document_id) is None:
        raise FileNotFoundError(f"Document {document_id!r} not found")


def get_history(document_id: str) -> list[ChatMessage]:
    _ensure_document_exists(document_id)
    return chat_store.get_chat_history(document_id)


def clear_history(document_id: str) -> bool:
    _ensure_document_exists(document_id)
    return chat_store.delete_chat(document_id)


def send_message(request: ChatRequest) -> ChatResponse:
    _ensure_document_exists(request.document_id)

    history = request.chat_history or chat_store.get_chat_history(request.document_id)
    response = rag_service.answer_question(
        document_id=request.document_id,
        question=request.question,
        chat_hist=history,
    )

    chat_store.add_message(
        request.document_id,
        ChatMessage(role="user", content=request.question),
    )
    chat_store.add_message(
        request.document_id,
        ChatMessage(role="assistant", content=response.answer),
    )
    return response