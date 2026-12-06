import json
from pathlib import Path

from app.schemas import ChatMessage

# Directory where all chat data will be stored
CHATS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "chats"


def _get_chat_file(document_id: str) -> Path:
    """Return the JSON file path for a given document's chat history."""
    safe_id = Path(document_id).name
    if not safe_id or safe_id != document_id:
        raise ValueError(f"Invalid document_id: {document_id!r}")
    return CHATS_DIR / f"{safe_id}.json"


def _load_data(document_id: str) -> list[dict]:
    target_file = _get_chat_file(document_id)
    if target_file.exists():
        with open(target_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def _save_data(messages: list[ChatMessage], document_id: str) -> None:
    CHATS_DIR.mkdir(parents=True, exist_ok=True)
    file_path = _get_chat_file(document_id)
    payload = [msg.model_dump() for msg in messages]
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def get_chat_history(document_id: str) -> list[ChatMessage]:
    raw_messages = _load_data(document_id)
    return [ChatMessage.model_validate(raw) for raw in raw_messages]


def add_message(document_id: str, message: ChatMessage) -> list[ChatMessage]:
    messages = get_chat_history(document_id)
    messages.append(message)
    _save_data(messages, document_id)
    return messages


def delete_chat(document_id: str) -> bool:
    target_file = _get_chat_file(document_id)
    if target_file.exists():
        target_file.unlink()
        return True
    return False
