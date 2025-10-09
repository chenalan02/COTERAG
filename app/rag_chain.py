import os
from typing import List, Dict, Any
from dotenv import load_dotenv

from pinecone import Pinecone
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

INDEX_NAME = os.getenv("PINECONE_INDEX", "pdf-rag")
NAMESPACE = "pdf"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")


def _retrieve_from_pinecone(question: str, k: int = 6) -> List[Dict[str, Any]]:
    """Embed the question and query Pinecone directly. Returns list of matches."""
    # 1) embed the query
    emb = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    qvec = emb.embed_query(question)

    # 2) pinecone client + query
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index(INDEX_NAME)

    res = index.query(
        vector=qvec,
        top_k=k,
        namespace=NAMESPACE,
        include_metadata=True,
    )

    return res.get("matches", []) or []


def answer_question(question: str, k: int = 6) -> Dict[str, Any]:
    """
    Retrieve top-k chunks from Pinecone, then ask ChatOpenAI to answer
    """
    matches = _retrieve_from_pinecone(question, k=k)

    # Extract text from whichever key your ingest used (works with your current ingest)
    def _extract_text(meta: Dict[str, Any]) -> str:
        if not meta:
            return ""
        # Try common keys in order
        return (
            meta.get("text")
            or meta.get("page_content")
            or meta.get("content")
            or ""
        )

    # Build context + source info
    sources = []
    context_snippets: List[str] = []
    for m in matches:
        meta = m.get("metadata") or {}
        text = _extract_text(meta).strip()
        if not text:
            continue
        context_snippets.append(text)
        sources.append({
            "source": os.path.basename(meta.get("source", "unknown")),
            "page": meta.get("page", "?"),
            "score": m.get("score", None),
            "snippet": text[:400]
        })

    if not context_snippets:
        return {
            "answer": "I don’t know.",
            "sources": []
        }

    # Keep context reasonably sized
    joined_context = "\n\n---\n\n".join(context_snippets)
    if len(joined_context) > 8000:
        joined_context = joined_context[:8000]
 
    # Ask the LLM using only the retrieved context
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are an assistant tasked with answering questions about the light novel classroom of the elite. "
         "Please answer given the context provided"),
        ("human",
         "Question: {question}\n\nContext:\n{context}\n\nAnswer:")
    ])

    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    messages = prompt.format_messages(question=question, context=joined_context)
    resp = llm.invoke(messages)

    return {
        "answer": (resp.content or "").strip(),
        "sources": sources
    }
