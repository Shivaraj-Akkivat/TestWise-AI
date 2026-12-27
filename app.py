"""TestWise AI - Streamlit web app.

Run with:  streamlit run app.py
Lets a user ask a QA question and see the RAG answer + evaluation score.
Users can also upload their own QA documents (.txt, .md).
"""

import streamlit as st

from src.rag import build_index, get_retriever, generate_answer, add_document
from src.evaluation import evaluate_one
from src.config import get_api_key
from src.data_loader import save_upload
from pathlib import Path

DOC = Path(__file__).resolve().parent / "data" / "playwright_qa_knowledge.txt"


@st.cache_resource
def get_index():
    """Build (or reuse) the ChromaDB index. Runs only once per session.

    WHY: Caching avoids re-embedding on every click, saving API quota.
    """
    if not Path("chroma_db").exists():
        build_index(DOC)
    return get_retriever()


st.title("TestWise AI")
st.caption("AI-Powered QA Knowledge Assistant - ask a Playwright question")

# --- Sidebar: upload your own documents ---
with st.sidebar:
    st.header("Upload QA Documents")
    uploaded = st.file_uploader(
        "Choose .txt or .md files",
        type=["txt", "md"],
        help="Upload your own QA knowledge documents to add to the assistant.",
    )
    if uploaded is not None and st.button("Add to Knowledge Base"):
        with st.spinner("Processing upload..."):
            try:
                saved_path = save_upload(uploaded.name, uploaded.getvalue())
                chunks_added = add_document(str(saved_path))
                st.success(f"Added {chunks_added} chunks from '{uploaded.name}'!")
                # Clear the cache so the next question uses the new index.
                st.cache_resource.clear()
            except Exception as e:
                st.error(f"Upload failed: {e}")

# --- Main: ask questions ---
question = st.text_input("Your question", placeholder="e.g. What is the Page Object Model?")

if st.button("Ask") and question.strip():
    with st.spinner("Thinking..."):
        try:
            get_api_key()  # fail early with a clear message if key missing
            result = evaluate_one(question)
        except Exception as e:
            st.error(f"Something went wrong: {e}")
        else:
            st.subheader("Answer")
            st.write(result["answer"])

            st.subheader("Evaluation (LLM-as-a-Judge)")
            col1, col2 = st.columns(2)
            col1.metric("Answer Relevancy", f"{result['answer_relevancy']:.2f}")
            col2.metric("Faithfulness", f"{result['faithfulness']:.2f}")