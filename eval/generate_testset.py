"""
generate_testset.py
-------------------
Generate a synthetic golden dataset using Ragas TestsetGenerator.

This script:
  1. Loads documents from data/ using LangChain DirectoryLoader
  2. Uses Ragas TestsetGenerator to create synthetic Q&A pairs
  3. Saves the result to eval/golden_dataset.csv

Run this once per major document update, then review and curate the output
before committing golden_dataset.csv to version control.

Usage:
    python eval/generate_testset.py
"""

import os
import sys

from dotenv import load_dotenv

# Load .env from project root
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from ragas.testset import TestsetGenerator
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_dataset.csv")
TESTSET_SIZE = 10
LLM_MODEL = "gemini-2.5-flash"
EMBEDDING_MODEL = "models/gemini-embedding-001"


def generate():
    """Generate a synthetic test set from the documents in data/."""
    print("=" * 60)
    print("  Ragas — Synthetic Golden Dataset Generator")
    print("=" * 60 + "\n")

    # Validate environment
    if not os.getenv("GOOGLE_API_KEY"):
        print("ERROR: GOOGLE_API_KEY not set in .env file.")
        print("Get a free key at https://aistudio.google.com/apikey")
        sys.exit(1)

    # Step 1: Load documents
    print("1. Loading documents from data/ ...")
    loader = DirectoryLoader(
        DATA_DIR,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()

    if not documents:
        print("   No documents found in data/. Add .txt files and re-run.")
        sys.exit(1)

    for doc in documents:
        source = os.path.basename(doc.metadata.get("source", "unknown"))
        doc.metadata["filename"] = source
        print(f"   - {source} ({len(doc.page_content)} chars)")

    # Step 2: Initialize generator
    print(f"\n2. Initializing TestsetGenerator (LLM: {LLM_MODEL}) ...")
    generator_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)
    )
    generator_embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    )

    generator = TestsetGenerator(
        llm=generator_llm,
        embedding_model=generator_embeddings,
    )

    # Step 3: Generate test set
    print(f"\n3. Generating {TESTSET_SIZE} synthetic test questions ...")
    print("   (This may take a few minutes due to LLM calls)\n")

    dataset = generator.generate_with_langchain_docs(
        documents=documents,
        testset_size=TESTSET_SIZE,
    )

    # Step 4: Save to CSV
    df = dataset.to_pandas()
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"\n4. Saved {len(df)} test cases to: {OUTPUT_PATH}")
    print(f"\n   Columns: {list(df.columns)}")
    print(f"\n   Preview (first 3 rows):")
    print(df.head(3).to_string(index=False, max_colwidth=60))

    print("\n" + "=" * 60)
    print("  IMPORTANT: Review the generated questions!")
    print("  Delete any nonsensical or low-quality entries,")
    print("  then commit golden_dataset.csv to version control.")
    print("=" * 60)


if __name__ == "__main__":
    generate()
