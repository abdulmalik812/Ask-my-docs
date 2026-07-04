"""
run_evaluation.py
-----------------
Evaluate the RAG pipeline against the golden dataset using Ragas metrics.

This script:
  1. Loads golden_dataset.csv
  2. Runs each question through the full RAG pipeline (app.py)
  3. Evaluates with Ragas metrics: faithfulness, answer_relevancy, context_precision
  4. Gates the build: exits with code 1 if any metric falls below threshold

Designed to be run by a CI server (e.g., GitHub Actions) on every push/PR.

Usage:
    python eval/run_evaluation.py
"""

import os
import sys

from dotenv import load_dotenv

# Load .env from project root
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics.collections import faithfulness, answer_relevancy, context_precision

# Add project root to path so we can import app.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import build_pipeline, query_pipeline

# --- Configuration ---
GOLDEN_DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_dataset.csv")

# CI gate thresholds — fail the build if any metric drops below these
THRESHOLDS = {
    "faithfulness": 0.85,
    "answer_relevancy": 0.85,
    "context_precision": 0.85,
}


def load_golden_dataset() -> pd.DataFrame:
    """Load the golden dataset from CSV."""
    if not os.path.exists(GOLDEN_DATASET_PATH):
        print(f"ERROR: Golden dataset not found at {GOLDEN_DATASET_PATH}")
        print("Run 'python eval/generate_testset.py' first to generate it.")
        sys.exit(1)

    df = pd.read_csv(GOLDEN_DATASET_PATH)
    print(f"   Loaded {len(df)} test cases from golden dataset.")
    return df


def run_pipeline_on_dataset(df: pd.DataFrame) -> dict:
    """Run the RAG pipeline on each question and collect results."""
    print("\n2. Running RAG pipeline on test questions ...")

    # Build pipeline once, reuse for all questions
    retriever, prompt, structured_llm = build_pipeline()

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    for i, row in df.iterrows():
        question = row.get("question", row.get("user_input", ""))
        ground_truth = row.get("ground_truth", row.get("reference", ""))

        if not question:
            print(f"   Skipping row {i}: no question found.")
            continue

        print(f"   [{i+1}/{len(df)}] {question[:80]}...")

        try:
            result = query_pipeline(
                question,
                retriever=retriever,
                prompt=prompt,
                structured_llm=structured_llm,
            )
            questions.append(question)
            answers.append(result["answer"])
            contexts.append(result["contexts"])
            ground_truths.append(str(ground_truth) if pd.notna(ground_truth) else "")
        except Exception as e:
            print(f"   Error on question {i+1}: {e}")
            questions.append(question)
            answers.append("Error generating answer.")
            contexts.append([])
            ground_truths.append(str(ground_truth) if pd.notna(ground_truth) else "")

    return {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }


def evaluate_with_ragas(data: dict) -> dict:
    """Run Ragas evaluation on the collected pipeline outputs."""
    print("\n3. Running Ragas evaluation ...")

    dataset = Dataset.from_dict(data)
    metrics = [faithfulness, answer_relevancy, context_precision]

    results = evaluate(dataset=dataset, metrics=metrics)
    return results


def gate_build(results: dict) -> bool:
    """Check if all metrics meet the CI gate thresholds."""
    print("\n4. CI Gate — Checking thresholds ...")
    all_passed = True

    for metric_name, threshold in THRESHOLDS.items():
        score = results.get(metric_name, 0.0)
        passed = score >= threshold
        status = "PASS" if passed else "FAIL"
        print(f"   {metric_name}: {score:.4f} (threshold: {threshold}) — {status}")
        if not passed:
            all_passed = False

    return all_passed


def run_evaluation():
    """Main evaluation flow."""
    print("=" * 60)
    print("  Ask My Docs — RAG Evaluation Pipeline (Ragas)")
    print("=" * 60 + "\n")

    # Validate environment
    missing = []
    if not os.getenv("GOOGLE_API_KEY"):
        missing.append("GOOGLE_API_KEY")
    if not os.getenv("COHERE_API_KEY"):
        missing.append("COHERE_API_KEY")
    if missing:
        print(f"ERROR: Missing API keys in .env: {', '.join(missing)}")
        sys.exit(1)

    # Step 1: Load golden dataset
    print("1. Loading golden dataset ...")
    df = load_golden_dataset()

    # Step 2: Run pipeline
    data = run_pipeline_on_dataset(df)

    if not data["question"]:
        print("\nERROR: No valid test cases to evaluate.")
        sys.exit(1)

    # Step 3: Evaluate
    results = evaluate_with_ragas(data)

    # Print full results
    print("\n" + "-" * 40)
    print("  Evaluation Results:")
    print("-" * 40)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")

    # Step 4: Gate
    passed = gate_build(results)

    print("\n" + "=" * 60)
    if passed:
        print("  BUILD PASSED — All metrics meet thresholds.")
        print("=" * 60)
        sys.exit(0)
    else:
        print("  BUILD FAILED — One or more metrics below threshold.")
        print("  Review your pipeline and re-run.")
        print("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    run_evaluation()
