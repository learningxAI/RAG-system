"""End-to-end scripted demo, ideal for a live walkthrough.

Ingests the sample documents into Pinecone, then runs a handful of
representative questions through the full RAG pipeline, printing the
retrieved chunks and final generated answer for each.

Run with:  python demo.py
"""
from src.rag_pipeline import RAGPipeline

SAMPLE_QUESTIONS = [
    "How many vacation days do employees get, and how are they accrued?",
    "What is the battery life and charging time of the RoboMower X1?",
    "How many approvals are required to merge a PR that touches motor control firmware?",
    "What happens if the RoboMower X1 detects heavy rain?",
    "What is the on-call rotation schedule for engineers?",
]


def main():
    print("=" * 70)
    print("RAG PIPELINE DEMO")
    print("=" * 70)

    print("\n[1/2] Initializing pipeline (Pinecone + Ollama)...")
    pipeline = RAGPipeline()

    print("[2/2] Ingesting sample documents from data/sample_docs ...")
    chunk_count = pipeline.ingest_documents("data/sample_docs")
    print(f"      -> {chunk_count} chunks embedded and upserted to Pinecone.\n")

    print("=" * 70)
    print("RUNNING SAMPLE QUERIES")
    print("=" * 70)

    for question in SAMPLE_QUESTIONS:
        print(f"\nQ: {question}")
        result = pipeline.query(question)

        print("\nRetrieved chunks:")
        for chunk in result.get("retrieved_chunks", []):
            preview = chunk["text"][:100].replace("\n", " ")
            print(f"  - [{chunk['source']}] (score={chunk['score']:.3f}) {preview}...")

        print(f"\nA: {result['answer']}")
        print(f"Sources: {', '.join(result['sources'])}")
        print("-" * 70)


if __name__ == "__main__":
    main()
