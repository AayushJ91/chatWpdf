from app.storage import vector_store
from app.schemas import ChatMessage, ChatResponse
from app.schemas.chat import SourceCitation
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL")

def _get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        google_api_key = GEMINI_API_KEY,
        model = CHAT_MODEL,
        temperature=0.2
    )


def _format_context(results: list[tuple[Document, float]]) -> str:
    sections: list[str] = []
    for doc, _ in results:
        page = doc.metadata.get("page", "?")
        content = doc.page_content.strip()
        if content:
            sections.append(f"[Page {page}]\n{content}")
    return "\n\n".join(sections)


def _build_sources(results: list[tuple[Document, float]]) -> list[SourceCitation]:
    sources: list[SourceCitation] = []
    for doc, score in results:
        page_number = max(1, int(doc.metadata.get("page", 1)))
        snippet = doc.page_content.strip()[:250]
        sources.append(
            SourceCitation(
                page_number=page_number,
                snippet=snippet,
                score=float(score),
            )
        )
    return sources
        

def answer_question(
    document_id: str,
    question: str,
    chat_hist: list[ChatMessage] | None = None,
    k: int = 4,
) -> ChatResponse:
    results = vector_store.search_chunks(
        document_id,
        query=question,
        k=k,
    )
    if not results:
        return ChatResponse(
            document_id=document_id,
            answer="I couldn't find any relevant content in this PDF.",
            sources=[],
        )

    context = _format_context(results)
    lc_history = [
        HumanMessage(content=msg.content)
        if msg.role == "user"
        else AIMessage(content=msg.content)
        for msg in (chat_hist or [])[-10:]
    ]

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant for answering questions about a PDF document. "
                "Answer using ONLY the provided context below. If the answer is not in the context, "
                "say you don't know based on this document. Cite page numbers when helpful.\n\n"
                "Context:\n{context}",
            ),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ]
    )

    chain = prompt | _get_llm()
    ai_message = chain.invoke(
        {
            "context": context,
            "chat_history": lc_history,
            "question": question,
        }
    )

    content = ai_message.content
    if isinstance(content, list):
        answer_text = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    else:
        answer_text = str(content).strip()

    return ChatResponse(
        document_id=document_id,
        answer=answer_text,
        sources=_build_sources(results),
    )