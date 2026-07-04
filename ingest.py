"""
ingest.py
---------
Data ingestion pipeline for Ask My Docs.

Loads documents from data/, chunks them using LangChain's RecursiveCharacterTextSplitter,
and builds two indexes:
  1. Dense Index — ChromaDB with Google Gemini embeddings
  2. Sparse Index — BM25 (pickled LangChain Document objects for metadata preservation)

Usage:
    python ingest.py
"""

import os
import pickle

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_db")
BM25_CHUNKS_PATH = os.path.join(BASE_DIR, "bm25_chunks.pkl")
COLLECTION_NAME = "acme_docs"

# Chunking parameters
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Embedding model (Google Gemini)
EMBEDDING_MODEL = "models/gemini-embedding-001"


def load_documents():
    """Load all .txt documents from the data/ directory using LangChain."""
    print("1. Loading documents from data/ ...")

    loader = DirectoryLoader(
        DATA_DIR,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    documents = loader.load()

    # Enrich metadata with clean source names
    for doc in documents:
        source_path = doc.metadata.get("source", "")
        filename = os.path.basename(source_path)
        doc.metadata["source"] = filename
        doc.metadata["doc_id"] = os.path.splitext(filename)[0]

    print(f"   Loaded {len(documents)} document(s):")
    for doc in documents:
        print(f"     - {doc.metadata['source']} ({len(doc.page_content)} chars)")

    return documents


def chunk_documents(documents):
    """Split documents into overlapping chunks with metadata."""
    print(f"\n2. Chunking documents (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}) ...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)

    # Add unique chunk IDs to metadata
    for i, chunk in enumerate(chunks):
        doc_id = chunk.metadata.get("doc_id", "unknown")
        chunk.metadata["chunk_id"] = f"{doc_id}_chunk_{i}"

    print(f"   Created {len(chunks)} chunks.")
    return chunks


def build_chroma_index(chunks):
    """Build the ChromaDB dense vector index."""
    print(f"\n3. Building ChromaDB dense index at {CHROMA_DB_DIR} ...")

    # Clear existing database if present
    if os.path.exists(CHROMA_DB_DIR):
        import shutil
        shutil.rmtree(CHROMA_DB_DIR)
        print("   Cleared existing ChromaDB database.")

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DB_DIR,
        collection_name=COLLECTION_NAME,
    )

    print(f"   Indexed {len(chunks)} chunks into ChromaDB.")
    print(f"   Embedding model: {EMBEDDING_MODEL}")
    return vectorstore


def build_bm25_index(chunks):
    """Save document chunks for BM25 retrieval at runtime."""
    print(f"\n4. Saving chunks for BM25 sparse index to {BM25_CHUNKS_PATH} ...")

    with open(BM25_CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)

    print(f"   Saved {len(chunks)} Document objects (with metadata) to pickle.")


def main():
    print("=" * 60)
    print("  Ask My Docs — Ingestion Pipeline")
    print("=" * 60 + "\n")

    # Validate environment
    if not os.getenv("GOOGLE_API_KEY"):
        print("ERROR: GOOGLE_API_KEY not set in .env file.")
        print("Get a free key at https://aistudio.google.com/apikey")
        return

    # Step 1: Load
    documents = load_documents()
    if not documents:
        print("\nNo documents found in data/. Add .txt files and re-run.")
        return

    # Step 2: Chunk
    chunks = chunk_documents(documents)

    # Step 3: Dense index (ChromaDB)
    build_chroma_index(chunks)

    # Step 4: Sparse index (BM25)
    build_bm25_index(chunks)

    print("\n" + "=" * 60)
    print("  Ingestion complete!")
    print(f"  - ChromaDB:  {CHROMA_DB_DIR}")
    print(f"  - BM25 data: {BM25_CHUNKS_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
