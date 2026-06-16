"""
Test retrieval from scratch vector database.
"""

from vector_store import ScratchVectorDB


DB_PATH = "data/processed/vector_db.pkl"


def print_results(query: str, top_k: int = 3) -> None:
    db = ScratchVectorDB.load(DB_PATH)
    results = db.search(query=query, top_k=top_k)

    print("\n" + "=" * 100)
    print(f"QUERY: {query}")
    print("=" * 100)

    for rank, (score, chunk) in enumerate(results, start=1):
        metadata = chunk.get("metadata", {})
        source_file = metadata.get("source_file", "unknown")

        print(f"\nRank {rank}")
        print(f"Score: {score:.4f}")
        print(f"Source: {source_file}")
        print("-" * 100)
        print(chunk["text"][:1000])
        print("-" * 100)


def main() -> None:
    test_queries = [
        "What is SIP in mutual funds?",
        "What is NAV?",
        "What is expense ratio?",
        "What are risks in mutual funds?",
        "What is ELSS?",
    ]

    for query in test_queries:
        print_results(query, top_k=3)


if __name__ == "__main__":
    main()