from app.schemas import DocumentInfo
from pathlib import Path
import json

DOCUMENTS_FILE = Path(__file__).resolve().parent.parent.parent / "data" / "documents.json"

def _load_all() -> dict[str, dict]:
    """Load the main documents mapping.
    
    Returns a dict of document_id -> raw document JSON.
    """
    try:
        if DOCUMENTS_FILE.exists():
            with open(DOCUMENTS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return {}
    
def _save_all(data: dict[str, dict]) -> None:
    DOCUMENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(DOCUMENTS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    
def save_document(doc: DocumentInfo) -> DocumentInfo:
    """Insert or update a document.
    
    Idempotent: if ID exists, merges; if not, inserts.
    """
    all_docs = _load_all()
    all_docs[doc.document_id] = doc.model_dump(mode="json")
    _save_all(all_docs)
    return doc

def get_document(document_id: str) -> DocumentInfo | None:
    data = _load_all()
    raw = data.get(document_id)
    return DocumentInfo.model_validate(raw) if raw is not None else None

def list_documents() -> list[DocumentInfo]:
    data = _load_all()
    return [DocumentInfo.model_validate(raw) for raw in data.values()]

def delete_document(document_id: str) -> bool:
    data = _load_all()
    if document_id not in data:
        return False
    del data[document_id]
    _save_all(data)
    return True