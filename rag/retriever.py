"""
Retriever for scratch TF-IDF Vector DB.

No pretrained embedder required.
"""

import logging
from typing import Dict, List

from rag.vector_store import ScratchVectorDB


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


class DocumentRetriever:
    def __init__(
        self,
        db_path: str = "data/processed/vector_db.pkl",
        top_k: int = 5,
        similarity_threshold: float = 0.0,
    ):
        self.db = ScratchVectorDB.load(db_path)
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

        logger.info("Retriever initialized with scratch vector DB")

    def retrieve(self, query: str) -> List[Dict]:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        results = self.db.search(query=query, top_k=self.top_k)

        documents = []

        for score, chunk in results:
            if score >= self.similarity_threshold:
                metadata = chunk.get("metadata", {})

                documents.append(
                    {
                        "text": chunk.get("text", ""),
                        "score": round(score, 4),
                        "source": metadata.get("source_file", "unknown"),
                        "metadata": metadata,
                    }
                )

        return documents

    def build_context(self, query: str) -> str:
        documents = self.retrieve(query)

        context_parts = []

        for idx, doc in enumerate(documents, start=1):
            context_parts.append(
                f"[Source {idx}: {doc['source']} | Score: {doc['score']}]\n"
                f"{doc['text']}"
            )

        return "\n\n".join(context_parts)


def main() -> None:
    retriever = DocumentRetriever(top_k=3)

    query = "What is SIP in mutual funds?"
    documents = retriever.retrieve(query)

    print(f"\nQuery: {query}")
    print("=" * 80)

    for idx, doc in enumerate(documents, start=1):
        print(f"\nResult {idx}")
        print(f"Score: {doc['score']}")
        print(f"Source: {doc['source']}")
        print("-" * 80)
        print(doc["text"][:800])


if __name__ == "__main__":
    main()