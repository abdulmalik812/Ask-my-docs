"""
app.py
------
Main runtime for Ask My Docs.

Implements the full RAG pipeline:
  1. Hybrid Retrieval — EnsembleRetriever (BM25 + ChromaDB) with Reciprocal Rank Fusion
  2. Cohere Reranking — Cross-encoder compresses 20 candidates to top 5
  3. Cited Answer Generation — Gemini with structured output (Pydantic schema)

Usage:
    python app.py
"""

import os
import json
import pickle
import warnings
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

# Suppress langchain-community sunset deprecation warning (BM25Retriever still works)
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"langchain_community")
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_cohere import CohereRerank
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_db")
BM25_CHUNKS_PATH = os.path.join(BASE_DIR, "bm25_chunks.pkl")
COLLECTION_NAME = "acme_docs"

# Model settings (Google Gemini)
EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-2.5-flash"
RERANK_MODEL = "rerank-english-v3.0"

# Retrieval settings
BM25_TOP_K = 10
CHROMA_TOP_K = 10
RERANK_TOP_N = 5
BM25_WEIGHT = 0.4
CHROMA_WEIGHT = 0.6


# --- Structured Output Schema ---
class CitedAnswer(BaseModel):
    """An answer with citations from source documents."""
    answer: str = Field(
        description="A comprehensive answer to the question, based only on the provided context."
    )
    citations: list[str] = Field(
        description="List of source document IDs (chunk_id values) that were used to compose the answer."
    )


# --- System Prompt ---
SYSTEM_PROMPT = """You are an expert assistant for Acme Corporation's internal documentation.
Your job is to answer employee questions accurately using ONLY the provided context documents.

RULES:
1. Answer ONLY based on the provided context. Do not use outside knowledge.
2. If the context does not contain enough information to answer, say so explicitly.
3. Be specific and cite exact details (numbers, dates, policies) from the context.
4. In your citations, include the chunk_id of every context document you used.
5. Keep your answer concise but thorough.
"""


def load_retrievers():
    """Load and initialize both retrievers."""
    # --- Dense Retriever (ChromaDB) ---
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DB_DIR,
    )
    chroma_retriever = vectorstore.as_retriever(
        search_kwargs={"k": CHROMA_TOP_K}
    )

    # --- Sparse Retriever (BM25) ---
    with open(BM25_CHUNKS_PATH, "rb") as f:
        bm25_docs = pickle.load(f)
    bm25_retriever = BM25Retriever.from_documents(bm25_docs, k=BM25_TOP_K)

    return chroma_retriever, bm25_retriever


def build_pipeline():
    """Build the full retrieval + reranking + generation pipeline."""
    chroma_retriever, bm25_retriever = load_retrievers()

    # --- Step 1: Hybrid Retrieval (EnsembleRetriever with RRF) ---
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, chroma_retriever],
        weights=[BM25_WEIGHT, CHROMA_WEIGHT],
    )

    # --- Step 2: Cohere Cross-Encoder Reranking ---
    compressor = CohereRerank(
        model=RERANK_MODEL,
        top_n=RERANK_TOP_N,
    )
    reranking_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=ensemble_retriever,
    )

    # --- Step 3: LLM with Structured Output ---
    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)
    structured_llm = llm.with_structured_output(CitedAnswer)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", """Context documents:
{context}

Question: {question}

Provide your answer with citations."""),
    ])

    return reranking_retriever, prompt, structured_llm


def format_docs_with_metadata(docs: list[Document]) -> str:
    """Format retrieved documents with their metadata for the LLM prompt."""
    formatted = []
    for doc in docs:
        chunk_id = doc.metadata.get("chunk_id", "unknown")
        source = doc.metadata.get("source", "unknown")
        formatted.append(
            f"[Document: {chunk_id} | Source: {source}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted)


def query_pipeline(
    question: str,
    retriever=None,
    prompt=None,
    structured_llm=None,
) -> dict:
    """
    Run the full RAG pipeline for a single question.

    Returns a dict with:
      - answer: str
      - citations: list[str]
      - contexts: list[str]  (the raw text of retrieved docs)
      - source_documents: list[Document]  (full Document objects)

    This function is importable by eval/run_evaluation.py.
    """
    # Build pipeline if not provided (for standalone use)
    if retriever is None or prompt is None or structured_llm is None:
        retriever, prompt, structured_llm = build_pipeline()

    # Step 1+2: Retrieve and rerank
    docs = retriever.invoke(question)

    # Step 3: Generate cited answer
    context_str = format_docs_with_metadata(docs)
    messages = prompt.invoke({
        "context": context_str,
        "question": question,
    })
    result: CitedAnswer = structured_llm.invoke(messages)

    return {
        "answer": result.answer,
        "citations": result.citations,
        "contexts": [doc.page_content for doc in docs],
        "source_documents": docs,
    }


def main():
    """Interactive CLI for Ask My Docs."""
    print("=" * 60)
    print("  Ask My Docs — Hybrid Search + Reranking + Citations")
    print("=" * 60 + "\n")

    # Validate environment
    missing = []
    if not os.getenv("GOOGLE_API_KEY"):
        missing.append("GOOGLE_API_KEY")
    if not os.getenv("COHERE_API_KEY"):
        missing.append("COHERE_API_KEY")
    if missing:
        print(f"ERROR: Missing API keys in .env: {', '.join(missing)}")
        return

    # Validate indexes exist
    if not os.path.exists(CHROMA_DB_DIR):
        print("ERROR: ChromaDB not found. Run 'python ingest.py' first.")
        return
    if not os.path.exists(BM25_CHUNKS_PATH):
        print("ERROR: BM25 index not found. Run 'python ingest.py' first.")
        return

    print("Loading pipeline...")
    retriever, prompt, structured_llm = build_pipeline()
    print("Pipeline ready!\n")

    while True:
        try:
            question = input("Ask a question (or 'quit' to exit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not question:
            continue

        print("\nSearching & reranking...")
        try:
            result = query_pipeline(
                question,
                retriever=retriever,
                prompt=prompt,
                structured_llm=structured_llm,
            )

            print(f"\nAnswer:\n{result['answer']}\n")

            if result["citations"]:
                print("Citations:")
                for cite in result["citations"]:
                    print(f"   - {cite}")
            else:
                print("No citations provided.")

            print(f"\nRetrieved {len(result['source_documents'])} context documents.")
            print("-" * 60 + "\n")

        except Exception as e:
            print(f"\nError: {e}\n")
            print("-" * 60 + "\n")


if __name__ == "__main__":
    main()
