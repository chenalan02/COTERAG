# 📄 RAG Starter (LangChain + Pinecone + Streamlit)

A clean starter kit that ingests your PDFs, indexes them in **Pinecone** using **LangChain**, and lets you ask questions in a **Streamlit** UI.

## 🔧 What’s inside

- **LangChain**: loaders, splitters, embeddings, retriever, RetrievalQA chain
- **Pinecone** : managed vector database
- **OpenAI**: embeddings + chat model
- **Streamlit**: simple local UI (ingest + ask)

## 🚀 Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run the UI
streamlit run ui/streamlit_app.py
```

## 🧠 How it works (end-to-end)

1. **Load PDFs** using LangChain's `PyPDFLoader` → one Document per page with metadata (`source`, `page`).
2. **Split text** using `RecursiveCharacterTextSplitter`
3. **Embed chunks** using `OpenAIEmbeddings` (default: `text-embedding-3-small`)
4. **Upsert to Pinecone** using `PineconeVectorStore`
5. **Ask** via a `RetrievalQA` chain: retrieve top-k chunks → stuff into a prompt → call chat model → show answer + sources.
