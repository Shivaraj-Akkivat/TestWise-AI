"""RAG pipeline for TestWise AI: index, retrieve, generate.

Modules: embeddings + ChromaDB vector store + Gemini LLM.
Uses LangChain as the glue between them.
"""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

from src.config import get_api_key
from src.data_loader import load_document, clean_text, chunk_text

CHROMA_DIR = "chroma_db"
COLLECTION = "testwise_qa"


def build_index(
    doc_path: str,
    persist_dir: str = CHROMA_DIR,
    collection: str = COLLECTION,
    max_chars: int = 400,
) -> Chroma:
    """Chunk a document, embed it, and store it in ChromaDB.

    WHY: This is the one-time 'ingest' step. It turns raw text into a
    searchable vector store so retrieval is fast later.
    """
    api_key = get_api_key()
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key,
    )
    text = clean_text(load_document(doc_path))
    chunks = chunk_text(text, max_chars=max_chars)

    # Documents for ChromaDB: real LangChain Document objects so the
    # retriever returns objects with .page_content and .metadata.
    docs = [Document(page_content=c,
                     metadata={"source": str(doc_path), "id": i})
            for i, c in enumerate(chunks)]

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name=collection,
    )
    return vectorstore


def add_document(
    doc_path: str,
    persist_dir: str = CHROMA_DIR,
    collection: str = COLLECTION,
    max_chars: int = 400,
) -> int:
    """Add a new document's chunks to an existing ChromaDB index.

    WHY: Lets users upload their own QA docs without rebuilding the
    whole index. Returns the number of chunks added.
    """
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=get_api_key(),
    )
    text = clean_text(load_document(doc_path))
    chunks = chunk_text(text, max_chars=max_chars)

    docs = [Document(page_content=c,
                     metadata={"source": str(doc_path), "id": i})
            for i, c in enumerate(chunks)]

    vectorstore = Chroma(
        persist_directory=persist_dir,
        collection_name=collection,
        embedding_function=embeddings,
    )
    vectorstore.add_documents(docs)
    return len(docs)


def get_retriever(persist_dir: str = CHROMA_DIR, collection: str = COLLECTION,
                  k: int = 3) -> Chroma:
    """Open an existing index and return a retriever.

    WHY: Separate from build_index so we only embed once, then reuse.
    k = how many top chunks to return per query.
    """
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=get_api_key(),
    )
    vectorstore = Chroma(
        persist_directory=persist_dir,
        collection_name=collection,
        embedding_function=embeddings,
    )
    return vectorstore.as_retriever(search_kwargs={"k": k})


def generate_answer(question: str, context_chunks: list[str]) -> str:
    """Ask Gemini to answer using the retrieved context.

    WHY: This is the 'generation' step. We ground the answer in the
    context so Gemini does not invent facts.
    """
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=get_api_key(),
        temperature=0,
    )
    context = "\n\n".join(context_chunks)
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    response = llm.invoke(prompt)
    return extract_text(response.content)


def extract_text(content) -> str:
    """Normalize Gemini's response content into a single string.

    WHY: Newer Gemini models return content as a list of blocks like
    [{'type': 'text', 'text': '...'}], while older ones return a plain
    string. This handles both so callers always get a clean string.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)