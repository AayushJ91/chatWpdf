from pathlib import Path
from app.schemas import ChatMessage

# Directory where all chat data will be stored
BASE_DIR = Path(__file__).parent.parent.parent / "data" / "chats"
BASE_DIR.mkdir(parents=True, exist_ok=True)



def get_chat_hist(document_id: str) -> list[ChatMessage]