import os
from typing import Tuple, List
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from utils.pinecone_setup import ensure_index, embedding_dim_for

load_dotenv()

PDF_DIR = os.getenv("PDF_DIR", "data")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
INDEX_NAME = os.getenv("PINECONE_INDEX", "pdf-rag")
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 150

def _load_all_pdfs(pdf_dir: str) -> List:
    docs = []
    for root, _, files in os.walk(pdf_dir):
        for fn in files:
            if fn.lower().endswith(".pdf"):
                loader = PyPDFLoader(os.path.join(root, fn))
                docs.extend(loader.load())  # one Document per page
    return docs

def _estimate_cost_from_chunks(chunks, model: str):
    # Approx tokens per chunk
    estimated_tokens = sum(len(chunk.page_content) // 4 for chunk in chunks)

    # Pricing
    if model == "text-embedding-3-small":
        per_token_price = 0.02 / 1_000_000
    elif model == "text-embedding-3-large":
        per_token_price = 0.13 / 1_000_000
    else:
        per_token_price = 0.0

    estimated_cost = estimated_tokens * per_token_price

    print(f"Chunks: {len(chunks)}")
    print(f"Estimated tokens (rough): {estimated_tokens}")
    print(f"Estimated cost: ${estimated_cost:.6f} USD")

    return estimated_tokens, estimated_cost

def ingest() -> Tuple[int, int]:
    docs = _load_all_pdfs(PDF_DIR)
    if not docs:
        return 0, 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True
    )
    chunks = splitter.split_documents(docs)
    _estimate_cost_from_chunks(chunks, EMBEDDING_MODEL)

    emb = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    dim = embedding_dim_for(EMBEDDING_MODEL)
    ensure_index(dim)

    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=emb,
        index_name=INDEX_NAME,
        namespace="pdf",
    )

    return len(docs), len(chunks)

if __name__ == "__main__":
    files, chunks = ingest()
    print(f"Ingested pages: {files}, chunks: {chunks}")
