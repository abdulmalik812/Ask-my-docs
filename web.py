"""
web.py
------
Flask web server for Ask My Docs.

Serves the chat UI and exposes the RAG pipeline as a REST API.

Usage:
    python web.py
"""

import os
import sys
import traceback

from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify

load_dotenv()

# Import pipeline from app.py
from app import build_pipeline, query_pipeline

app = Flask(__name__)

# Build pipeline once at startup
print("Loading RAG pipeline...")
retriever, prompt, structured_llm = build_pipeline()
print("Pipeline ready!")


@app.route("/")
def index():
    """Serve the chat UI."""
    return render_template("index.html")


@app.route("/api/query", methods=["POST"])
def api_query():
    """Handle a user question and return the RAG pipeline response."""
    data = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "No question provided."}), 400

    try:
        result = query_pipeline(
            question,
            retriever=retriever,
            prompt=prompt,
            structured_llm=structured_llm,
        )

        # Build source info for each context document
        sources = []
        for doc in result.get("source_documents", []):
            sources.append({
                "chunk_id": doc.metadata.get("chunk_id", "unknown"),
                "source": doc.metadata.get("source", "unknown"),
                "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
            })

        return jsonify({
            "answer": result["answer"],
            "citations": result["citations"],
            "sources": sources,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/health")
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
