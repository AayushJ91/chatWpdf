from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Single turn in a conversation history."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class SourceCitation(BaseModel):
    """PDF page reference supporting an answer."""

    page_number: int = Field(..., ge=1, description="1-based page number in the PDF.")
    snippet: str = Field(..., description="Relevant excerpt from the PDF chunk.")
    score: float | None = Field(default=None, description="Similarity score from retrieval.")


class ChatRequest(BaseModel):
    """Request payload for asking a question about an uploaded PDF."""

    document_id: str = Field(..., min_length=1, description="Target PDF document ID.")
    question: str = Field(..., min_length=1, max_length=2000, description="User's question.")
    chat_history: list[ChatMessage] = Field(
        default_factory=list,
        description="Optional prior conversation turns for context.",
    )


class ChatResponse(BaseModel):
    """Response payload containing the answer and PDF citations."""

    document_id: str
    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
