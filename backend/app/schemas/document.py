from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class DocumentUploadResponse(BaseModel):
    """Response returned after uploading and indexing a PDF."""

    document_id: str = Field(..., description="Unique identifier for the uploaded PDF.")
    filename: str = Field(..., description="Original uploaded file name.")
    page_count: int = Field(..., ge=1, description="Total number of pages in the PDF.")
    chunk_count: int = Field(..., ge=0, description="Number of text chunks indexed.")
    status: Literal["processed", "failed"] = "processed"


class DocumentInfo(BaseModel):
    """Metadata for an indexed PDF document."""

    document_id: str
    filename: str
    page_count: int = Field(..., ge=1)
    uploaded_at: datetime


class DocumentDeleteResponse(BaseModel):
    """Response returned when deleting an indexed PDF."""

    document_id: str
    deleted: bool
