"""Provider-independent composition of the indexed Clockwrk chat service."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.chat_service import ChatService, GreetingFirstChatService
from app.config import Settings
from content.chroma_retriever import ChromaRetriever
from content.chroma_store import ChromaVectorStore, VectorStore
from content.embeddings import Embedder
from content.llm import LLMProvider, OpenAICompatibleProvider
from content.rag import RAGService

if TYPE_CHECKING:
    from content.retrieval import Retriever


def build_indexed_chat_service(
    settings: Settings,
    store: VectorStore | None = None,
    embedder: Embedder | None = None,
    llm: LLMProvider | None = None,
) -> ChatService:
    """Compose Chroma retrieval, local embeddings, Gemini-compatible LLM, and RAG."""
    vector_store = store if store is not None else ChromaVectorStore(settings)
    vector_embedder = embedder if embedder is not None else Embedder()
    model = llm if llm is not None else OpenAICompatibleProvider(settings)
    retriever: Retriever = ChromaRetriever(vector_store, vector_embedder)
    return GreetingFirstChatService(RAGService(retriever, model, settings))
