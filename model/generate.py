"""
Generate text from trained MiniGPT checkpoint.
"""

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from model.model import GPTConfig, MiniGPT


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CHECKPOINT_PATH = "checkpoints/mutualfund_gpt.pt"
TOKENIZER_PATH = "tokenizer/mutualfund_tokenizer.json"


def load_model() -> MiniGPT:
    config = GPTConfig(
        vocab_size=8000,
        block_size=256,
        n_embd=128,
        n_head=4,
        n_layer=2,
        dropout=0.2,
    )

    model = MiniGPT(config)
    state_dict = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model


def top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: int = 40,
    top_p: float = 0.9,
) -> torch.Tensor:
    if top_k > 0:
        values, _ = torch.topk(logits, top_k)
        min_value = values[:, -1].unsqueeze(1)
        logits = torch.where(logits < min_value, torch.full_like(logits, -float("inf")), logits)

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        remove_mask = cumulative_probs > top_p
        remove_mask[:, 1:] = remove_mask[:, :-1].clone()
        remove_mask[:, 0] = False

        indices_to_remove = sorted_indices[remove_mask]
        logits[:, indices_to_remove] = -float("inf")

    return logits


@torch.no_grad()
def generate_text(
    prompt: str,
    max_new_tokens: int = 40,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
) -> str:
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    model = load_model()

    encoded = tokenizer.encode(prompt)
    idx = torch.tensor([encoded.ids], dtype=torch.long, device=DEVICE)

    eos_id = tokenizer.token_to_id("<eos>")

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.block_size :]

        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature

        logits = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
        probs = F.softmax(logits, dim=-1)

        next_id = torch.multinomial(probs, num_samples=1)

        if eos_id is not None and next_id.item() == eos_id:
            break

        idx = torch.cat([idx, next_id], dim=1)

        # Stop immediately if these tokens are generated
        current_text = tokenizer.decode(idx[0].tolist())
        if any(current_text.endswith(s) for s in ["<QUESTION>", "Question:", "<END>"]):
            break

    return tokenizer.decode(idx[0].tolist())


def main() -> None:
    prompts = [
        """Context: A Systematic Investment Plan or SIP is a method of investing a fixed amount regularly in a mutual fund scheme.

Question: What is SIP?

Answer:""",

        """Context: NAV stands for Net Asset Value. It represents the per-unit value of a mutual fund scheme.

Question: What is NAV?

Answer:""",

        """Context: ELSS stands for Equity Linked Savings Scheme. It is a tax-saving mutual fund scheme with a lock-in period.

Question: What is ELSS?

Answer:""",

        """Context: A mutual fund pools money from many investors and invests it in securities such as stocks, bonds, or money market instruments.

Question: What is a mutual fund?

Answer:""",

        """Context: Mutual fund investments are subject to market risks. Returns are not guaranteed and the value of investments can go up or down.

Question: What are risks in mutual funds?

Answer:""",
    ]

    for prompt in prompts:
        print("\n" + "=" * 100)
        print("PROMPT:")
        print(prompt)
        print("-" * 100)
        print("GENERATED:")
        print(generate_text(prompt))


if __name__ == "__main__":
    main()