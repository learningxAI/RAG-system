"""Command-line interface for the RAG pipeline.

Usage:
    python -m src.cli ingest --path data/sample_docs
    python -m src.cli query --question "What is the vacation policy?"
    python -m src.cli chat
"""
import argparse

from src.rag_pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description="RAG pipeline CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents into the vector store")
    ingest_parser.add_argument("--path", required=True, help="Path to a .txt file or directory of .txt files")

    query_parser = subparsers.add_parser("query", help="Ask a single question")
    query_parser.add_argument("--question", required=True)
    query_parser.add_argument("--top-k", type=int, default=None)

    subparsers.add_parser("chat", help="Interactive chat loop")

    args = parser.parse_args()
    pipeline = RAGPipeline()

    if args.command == "ingest":
        count = pipeline.ingest_documents(args.path)
        print(f"Ingested {count} chunks from '{args.path}'.")

    elif args.command == "query":
        kwargs = {"top_k": args.top_k} if args.top_k else {}
        result = pipeline.query(args.question, **kwargs)
        _print_result(args.question, result)

    elif args.command == "chat":
        print("RAG chat — type 'exit' to quit.\n")
        while True:
            question = input("You: ").strip()
            if question.lower() in {"exit", "quit"}:
                break
            if not question:
                continue
            result = pipeline.query(question)
            _print_result(question, result)


def _print_result(question: str, result: dict):
    print(f"\nQ: {question}")
    print(f"A: {result['answer']}")
    if result.get("sources"):
        print(f"Sources: {', '.join(result['sources'])}")
    print()


if __name__ == "__main__":
    main()
