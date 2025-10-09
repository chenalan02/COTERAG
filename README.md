# 📄 RAG Starter (LangChain + Pinecone + Streamlit)

A clean starter kit that ingests your PDFs, indexes them in **Pinecone** using **LangChain**, and lets you ask questions in a **Streamlit** UI.

## 🔧 What’s inside

- **LangChain**: loaders, splitters, embeddings, retriever, RetrievalQA chain
- **Pinecone (serverless)**: managed vector database (no local DB to run)
- **OpenAI**: embeddings + chat model (swap as you like)
- **Streamlit**: simple local UI (ingest + ask)
- **No backend server required**: Streamlit calls LangChain directly

## ✅ Prereqs

- Python 3.10+
- OpenAI API key
- Pinecone account + API key (Serverless index)

## 🚀 Quickstart

```bash
# 1) Unzip and cd in
cd rag-langchain-pinecone

# 2) Create venv + install
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3) Configure secrets
cp .env.example .env
# edit .env with your keys and (optionally) model names

# 4) Put PDFs in data/raw_pdfs/
mkdir -p data/raw_pdfs
# drop your files there

# 5) Run the UI
streamlit run ui/streamlit_app.py
# A browser will open at http://localhost:8501
```

## 🧠 How it works (end-to-end)

1. **Load PDFs** using LangChain's `PyPDFLoader` → one Document per page with metadata (`source`, `page`).
2. **Split text** using `RecursiveCharacterTextSplitter` → ~1k-char chunks with overlap.
3. **Embed chunks** using `OpenAIEmbeddings` (default: `text-embedding-3-small`).
4. **Upsert to Pinecone** using `PineconeVectorStore` (creates the index if it doesn't exist).
5. **Ask** via a `RetrievalQA` chain: retrieve top-k chunks → stuff into a prompt → call chat model → show answer + sources.
