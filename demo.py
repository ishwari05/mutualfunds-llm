"""
Interactive demo for the Mutual Fund AI Assistant.

Retrieves relevant document chunks → builds RAG prompt → generates with MiniGPT.

Run from project root:
    python demo.py
"""

import os
import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.ERROR)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag.rag_pipeline import RAGPipeline

DISCLAIMER = (
    "\n⚠️  DISCLAIMER: This is educational information only and "
    "not financial advice. Mutual fund investments are subject to "
    "market risks. Please read all scheme-related documents carefully "
    "before investing."
)

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║          💰  MUTUAL FUND AI ASSISTANT  💰                    ║
║          Built from scratch · No pretrained models          ║
╠══════════════════════════════════════════════════════════════╣
║  Ask anything about: SIPs · NAV · ETFs · ELSS · Bonds       ║
║  Expense Ratios · Risk · Asset Allocation · Taxation         ║
║                                                              ║
║  Type 'exit' to quit.                                        ║
╚══════════════════════════════════════════════════════════════╝
"""


def run():
    print("Loading AI model and knowledge base... Please wait.\n")
    try:
        pipeline = RAGPipeline(top_k=3)
    except Exception as e:
        print(f"\n❌ Failed to load pipeline: {e}")
        print("Make sure you have run:")
        print("  1. python scripts/build_final_corpus.py")
        print("  2. python rag/chunker.py")
        print("  3. python rag/vector_store.py")
        print("  4. python -m model.train")
        sys.exit(1)

    os.system("clear" if os.name == "posix" else "cls")
    print(BANNER)

    while True:
        try:
            query = input("\n👤 You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye! Happy Investing. 👋")
            break

        if not query:
            continue

        if query.lower() in ("exit", "quit", "q", "bye"):
            print("\nGoodbye! Happy Investing. 👋")
            break

        print("\n⏳ Searching knowledge base and generating answer...\n")

        try:
            # Retrieve sources
            docs = pipeline.retriever.retrieve(query)
            # Generate answer
            answer = pipeline.generate_answer(query, max_new_tokens=120)

            print("─" * 62)
            print(f"🤖 Answer:\n\n{answer.strip()}")
            print("─" * 62)

            print("\n📚 Sources Retrieved:")
            if docs:
                for i, doc in enumerate(docs, 1):
                    score = doc.get("score", 0)
                    source = doc.get("source", "unknown")
                    preview = doc["text"][:120].replace("\n", " ")
                    print(f"  {i}. [{score:.3f}] {source}")
                    print(f"     └─ {preview}...")
            else:
                print("  No relevant sources found.")

            print(DISCLAIMER)

        except Exception as e:
            print(f"\n❌ Error generating answer: {e}")


if __name__ == "__main__":
    run()
