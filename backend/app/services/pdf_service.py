from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.schemas import DocumentDeleteResponse, DocumentInfo, DocumentUploadResponse
from app.storage import chat_store, document_store, vector_store

UPLOADS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "uploads"


def _get_pdf_path(document_id: str) -> Path:
    """Return the filesystem path for a stored PDF."""
    safe_id = Path(document_id).name
    if not safe_id or safe_id != document_id:
        raise ValueError(f"Invalid document_id: {document_id!r}")
    return UPLOADS_DIR / f"{safe_id}.pdf"


def upload_and_index_pdf(
    file_bytes: bytes,
    filename: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> DocumentUploadResponse:
    """Save an uploaded PDF, split it into chunks, index vectors, and record metadata."""
    clean_name = Path(filename).name
    if not clean_name.lower().endswith(".pdf"):
        raise ValueError("Only .pdf files are supported.")
    if not file_bytes:
        raise ValueError("Uploaded PDF file is empty.")

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    document_id = uuid4().hex
    pdf_path = _get_pdf_path(document_id)
    pdf_path.write_bytes(file_bytes)

    try:
        pages = PyPDFLoader(str(pdf_path)).load()
        if not pages:
            raise ValueError("PDF contains no readable pages.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        chunks = splitter.split_documents(pages)

        for chunk in chunks:
            raw_page = chunk.metadata.get("page", 0)
            chunk.metadata["page"] = int(raw_page) + 1

        chunk_count = vector_store.add_documents(document_id, chunks)
        document_store.save_document(
            DocumentInfo(
                document_id=document_id,
                filename=clean_name,
                page_count=len(pages),
                uploaded_at=datetime.now(timezone.utc),
            )
        )
    except Exception:
        pdf_path.unlink(missing_ok=True)
        raise

    return DocumentUploadResponse(
        document_id=document_id,
        filename=clean_name,
        page_count=len(pages),
        chunk_count=chunk_count,
        status="processed",
    )


def list_pdfs() -> list[DocumentInfo]:
    """Return metadata for all uploaded PDFs."""
    return document_store.list_documents()


def delete_pdf(document_id: str) -> DocumentDeleteResponse:
    """Delete a PDF file along with its vectors, chat history, and metadata."""
    pdf_path = _get_pdf_path(document_id)
    pdf_path.unlink(missing_ok=True)
    vector_store.delete_document(document_id)
    chat_store.delete_chat(document_id)
    deleted = document_store.delete_document(document_id)
    return DocumentDeleteResponse(document_id=document_id, deleted=deleted)
