import os
from dotenv import load_dotenv
from pathlib import Path
from huggingface_hub import InferenceClient
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")


VECTOR_DB_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "vectordb"
COLLECTION_NAME = "chatwpdf_chunks"


def _get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=os.getenv("GEMINI_API_KEY"),
        # Optional: reduce from 3072 to 768 or 1536 for faster vector search
        output_dimensionality=768,
    )


def get_vector_store() -> Chroma:
    """Return the persistent Chroma vector store."""
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=_get_embeddings(),
        persist_directory=str(VECTOR_DB_DIR),
    )


def add_documents(document_id: str, chunks: list[Document]) -> int:
    """Index LangChain Document chunks for a given PDF document_id."""
    if not chunks:
        return 0
    for chunk in chunks:
        chunk.metadata["document_id"] = document_id
    ids = [f"{document_id}_{i}" for i in range(len(chunks))]
    get_vector_store().add_documents(documents=chunks, ids=ids)
    return len(chunks)


def search_chunks(
    document_id: str, query: str, k: int = 4
) -> list[tuple[Document, float]]:
    """Retrieve the top-k matching chunks and scores for a specific document."""
    return get_vector_store().similarity_search_with_score(
        query, k=k, filter={"document_id": document_id}
    )


def delete_document(document_id: str) -> None:
    """Delete all indexed chunks belonging to a document_id."""
    get_vector_store().delete(where={"document_id": document_id})
