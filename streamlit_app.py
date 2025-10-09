import os
import streamlit as st
from dotenv import load_dotenv

from app.ingest import ingest
from app.rag_chain import answer_question

load_dotenv()

st.set_page_config(page_title="PDF RAG", page_icon="📄", layout="wide")
st.title("📄 PDF RAG — OpenAI + Pinecone (Minimal)")

with st.sidebar:
    st.header("Ingestion")
    st.write("Put PDFs in `data/raw_pdfs/` then click ingest.")
    if st.button("Ingest PDFs"):
        with st.spinner("Ingesting (parse → split → embed → upsert)..."):
            pages, chunks = ingest()
        st.success(f"Ingested pages: {pages}, chunks: {chunks}")

st.header("Ask a question")
top_k = st.number_input("Top-K chunks", min_value=1, max_value=50, value=8, step=1)
q = st.text_input("Your question")

if st.button("Ask") and q.strip():
    with st.spinner("Thinking..."):
        res = answer_question(q, k=int(top_k))

        st.markdown("### Answer")
        st.markdown(res.get("answer", "_No answer_"))

        sources = res.get("sources", [])
        if sources:
            st.markdown("### Sources")
            for i, s in enumerate(sources, 1):
                st.markdown(f"{i}. `{s.get('source','unknown')}` — p.{s.get('page','?')} (score: {s.get('score')})")
                st.text(s.get("snippet", "")[:400])
        else:
            st.warning("No docs retrieved for this query.")
