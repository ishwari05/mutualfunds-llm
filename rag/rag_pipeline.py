"""
Scratch RAG pipeline for MutualFund-LLM.
Retrieval → Context Building → Prompt → MiniGPT Generation
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

from rag.retriever import DocumentRetriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class MiniGPTGenerator:
    """
    Wrapper around the scratch MiniGPT for text generation.
    Loaded lazily so the pipeline works even if checkpoint is not yet ready.
    """

    # Patterns that signal the model has started hallucinating or looping
    _STOP_PHRASES = [
        "\n\n", "Question:", "Context:", "http", "www.", "©", "Source",
        "Asia/Calcutta", "Tel:", "Email:", "Disclaimer:", "SEBI Reg",
    ]

    def __init__(
        self,
        checkpoint_path: str = "checkpoints/mutualfund_gpt.pt",
        tokenizer_path: str = "tokenizer/mutualfund_tokenizer.json",
        max_new_tokens: int = 80,
        temperature: float = 0.5,   # Lower = more focused
        top_k: int = 30,
    ):
        self.checkpoint_path = checkpoint_path
        self.tokenizer_path = tokenizer_path
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.repetition_penalty = 1.2 # Prevent loops
        self._model = None
        self._tokenizer = None

    def _load(self):
        """Lazy-load model and tokenizer."""
        if self._model is not None:
            return
        import torch
        import torch.nn.functional as F
        from tokenizers import Tokenizer
        from model.model import GPTConfig, MiniGPT

        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        if not Path(self.checkpoint_path).exists():
            raise FileNotFoundError(
                f"No checkpoint at {self.checkpoint_path}. "
                "Please train the model first: python -m model.train"
            )

        config = GPTConfig(
            vocab_size=8000,
            block_size=512,
            n_embd=128,
            n_head=4,
            n_layer=2,
            dropout=0.0,  # No dropout at inference
        )
        self._model = MiniGPT(config)
        state = torch.load(self.checkpoint_path, map_location=self._device)
        self._model.load_state_dict(state)
        self._model.to(self._device)
        self._model.eval()

        self._tokenizer = Tokenizer.from_file(self.tokenizer_path)
        logger.info("MiniGPT checkpoint loaded: %s", self.checkpoint_path)

    def generate(self, prompt: str, max_new_tokens: Optional[int] = None) -> str:
        """Generate text from a prompt, stopping at sentence boundaries."""
        import torch
        import torch.nn.functional as F

        self._load()
        n_tokens = max_new_tokens or self.max_new_tokens

        encoded = self._tokenizer.encode(prompt)
        idx = torch.tensor([encoded.ids], dtype=torch.long, device=self._device)
        eos_id = self._tokenizer.token_to_id("<eos>")
        prompt_len = len(encoded.ids)

        generated_ids = []
        for _ in range(n_tokens):
            idx_cond = idx[:, -256:]
            with torch.no_grad():
                logits, _ = self._model(idx_cond)
            logits = logits[:, -1, :] / self.temperature

            if self.top_k > 0:
                values, _ = torch.topk(logits, self.top_k)
                logits[logits < values[:, -1:]] = -float("inf")

            # Repetition penalty
            if self.repetition_penalty != 1.0:
                for past_id in set(generated_ids):
                    if logits[0, past_id] > 0:
                        logits[0, past_id] /= self.repetition_penalty
                    else:
                        logits[0, past_id] *= self.repetition_penalty

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

            if eos_id is not None and next_id.item() == eos_id:
                break

            generated_ids.append(next_id.item())
            idx = torch.cat([idx, next_id], dim=1)

            # Decode only the generated portion and check for stop patterns
            current_generated = self._tokenizer.decode(generated_ids)
            for phrase in self._STOP_PHRASES:
                if phrase in current_generated:
                    # Stop before the bad phrase
                    current_generated = current_generated.split(phrase)[0]
                    return self._trim_to_sentence(current_generated)

        full_output = self._tokenizer.decode(generated_ids)
        return self._trim_to_sentence(full_output)

    @staticmethod
    def _trim_to_sentence(text: str) -> str:
        """Keep only complete sentences (up to first 2), trim trailing noise."""
        text = text.strip()
        if not text:
            return ""
        # Split on sentence-ending punctuation
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Deduplicate sentences (post-processing)
        seen = set()
        good = []
        for s in sentences:
            s_clean = s.strip()
            if len(s_clean) > 10 and s_clean not in seen:
                seen.add(s_clean)
                good.append(s_clean)
                
        # Return cleanly truncated sentences
        return " ".join(good[:3]) if good else text[:300]



class RAGPipeline:
    """
    Full RAG pipeline using scratch TF-IDF vector DB + scratch MiniGPT.
    No pretrained embeddings or external LLM APIs.
    """

    def __init__(
        self,
        db_path: str = "data/processed/vector_db.pkl",
        checkpoint_path: str = "checkpoints/mutualfund_gpt.pt",
        tokenizer_path: str = "tokenizer/mutualfund_tokenizer.json",
        top_k: int = 3,
    ):
        self.retriever = DocumentRetriever(
            db_path=db_path,
            top_k=top_k,
            similarity_threshold=0.0,
        )
        self.generator = MiniGPTGenerator(
            checkpoint_path=checkpoint_path,
            tokenizer_path=tokenizer_path,
        )
        self.top_k = top_k
        logger.info("RAG pipeline initialized")

    def generate_answer(self, query: str, max_new_tokens: int = 80) -> str:
        """Retrieve relevant chunks and generate or extract an answer."""
        docs = self.retriever.retrieve(query)
        if not docs:
            return "I do not have relevant information in my knowledge base to answer this question."

        context = self._build_context(docs)
        prompt = self._build_prompt(query, context)

        answer = ""
        try:
            raw = self.generator.generate(prompt, max_new_tokens=max_new_tokens)
            # Strip prompt prefix if echoed back
            if "Answer:" in raw:
                answer = raw.split("Answer:")[-1].strip()
            else:
                answer = raw.strip()
        except FileNotFoundError:
            pass

        # If generation is too short or empty, fall back to retrieved excerpt
        if len(answer.split()) < 10:
            best = docs[0]["text"]
            # Take the first 3 meaningful sentences from the best chunk
            import re
            sentences = re.split(r'(?<=[.!?])\s+', best)
            good = [s.strip() for s in sentences if len(s.strip()) > 30]
            answer = " ".join(good[:3]) if good else best[:400]
            answer += "\n\n[Retrieved from: {}]".format(docs[0]["source"])

        return answer

    def query(self, query: str, return_sources: bool = True) -> Dict:
        """Full RAG query returning answer, prompt, and sources."""
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        docs = self.retriever.retrieve(query)

        if not docs:
            return {
                "query": query,
                "answer": "No relevant context found.",
                "context": "",
                "prompt": "",
                "sources": [],
            }

        context = self._build_context(docs)
        prompt = self._build_prompt(query, context)

        try:
            answer = self.generator.generate(prompt)
            if "Answer:" in answer:
                answer = answer.split("Answer:")[-1].strip()
        except FileNotFoundError:
            answer = "Generator not ready. Run python -m model.train first."

        result = {
            "query": query,
            "answer": answer,
            "context": context,
            "prompt": prompt,
        }

        if return_sources:
            result["sources"] = [
                {
                    "source": d["source"],
                    "score": d["score"],
                    "preview": d["text"][:250],
                }
                for d in docs
            ]

        return result

    def _build_context(self, docs: List[Dict]) -> str:
        blocks = []
        for idx, doc in enumerate(docs, 1):
            blocks.append(
                f"[Source {idx}: {doc['source']} | Score: {doc['score']}]\n{doc['text']}"
            )
        return "\n\n".join(blocks)

    def _build_prompt(self, query: str, context: str) -> str:
        # Trim context to fit within block_size budget (keep ~700 chars, but now block is 512, so ~1500 chars)
        context_trimmed = context[:1500]
        return (
            f"### Context:\n{context_trimmed}\n\n"
            f"### Task:\nAnswer ONLY using the context.\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )

    def batch_query(self, queries: List[str]) -> List[Dict]:
        return [self.query(q) for q in queries]


def main() -> None:
    pipeline = RAGPipeline(top_k=3)
    query = "What is SIP in mutual funds?"
    result = pipeline.query(query)

    print("\nRAG Pipeline Test")
    print("=" * 80)
    print(f"Query: {result['query']}")

    print("\nSources:")
    for source in result.get("sources", []):
        print(f"  - {source['source']} | Score: {source['score']}")

    print("\nAnswer:")
    print("-" * 80)
    print(result["answer"][:1000])


if __name__ == "__main__":
    main()