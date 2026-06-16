"""
Scratch RAG pipeline for MutualFund-LLM.

Current stage:
Retrieval → Context Building → Prompt Construction

Later stage:
Retrieval → Context Building → Scratch MiniGPT Generation
"""

import logging
from typing import Dict, List, Optional

from rag.retriever import DocumentRetriever


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    RAG pipeline using scratch TF-IDF vector DB.

    This version does not use pretrained embeddings or external LLM APIs.
    """

    def __init__(
        self,
        db_path: str = "data/processed/vector_db.pkl",
        top_k: int = 3,
        generator: Optional[object] = None,
    ):
        self.retriever = DocumentRetriever(
            db_path=db_path,
            top_k=top_k,
            similarity_threshold=0.0,
        )
        self.generator = generator
        self.top_k = top_k

        logger.info("Scratch RAG pipeline initialized")

    def query(self, query: str, return_sources: bool = True) -> Dict:
        """
        Run RAG query.

        If generator is not available, returns prompt/context only.
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        retrieved_docs = self.retriever.retrieve(query)

        if not retrieved_docs:
            return {
                "query": query,
                "answer": "No relevant context found.",
                "context": "",
                "prompt": "",
                "sources": [],
            }

        context = self._build_context(retrieved_docs)
        prompt = self._build_prompt(query, context)

        if self.generator is not None:
            answer = self.generator.generate(prompt)
        else:
            answer = (
                "Generator not connected yet. "
                "Below is the retrieved context and prompt for the future LLM."
            )

        result = {
            "query": query,
            "answer": answer,
            "context": context,
            "prompt": prompt,
        }

        if return_sources:
            result["sources"] = [
                {
                    "source": doc["source"],
                    "score": doc["score"],
                    "preview": doc["text"][:250],
                }
                for doc in retrieved_docs
            ]

        return result

    def _build_context(self, docs: List[Dict]) -> str:
        """Build formatted context from retrieved documents."""
        context_blocks = []

        for idx, doc in enumerate(docs, start=1):
            block = (
                f"[Source {idx}: {doc['source']} | Score: {doc['score']}]\n"
                f"{doc['text']}"
            )
            context_blocks.append(block)

        return "\n\n".join(context_blocks)

    def _build_prompt(self, query: str, context: str) -> str:
        """Build finance-safe RAG prompt."""
        return f"""
You are a mutual fund education assistant.

Rules:
- Answer only using the provided context.
- Do not give personalized investment advice.
- Do not recommend specific funds.
- If the context does not contain the answer, say: "I do not know based on the provided documents."
- Keep the answer simple and beginner-friendly.
- Add a short disclaimer: "Mutual fund investments are subject to market risks."

Context:
{context}

Question:
{query}

Answer:
""".strip()

    def batch_query(self, queries: List[str]) -> List[Dict]:
        """Run multiple queries."""
        return [self.query(query) for query in queries]


def main() -> None:
    pipeline = RAGPipeline(top_k=3)

    query = "What is SIP in mutual funds?"
    result = pipeline.query(query)

    print("\nRAG Pipeline Test")
    print("=" * 80)
    print(f"Query: {result['query']}")

    print("\nSources:")
    for source in result["sources"]:
        print(f"- {source['source']} | Score: {source['score']}")

    print("\nPrompt:")
    print("-" * 80)
    print(result["prompt"][:3000])


if __name__ == "__main__":
    main()