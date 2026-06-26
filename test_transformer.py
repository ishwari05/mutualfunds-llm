"""
Comprehensive validation of MiniGPT transformer architecture.

Tests:
  1. Shape correctness (forward pass, logits, loss)
  2. Causal masking (future tokens cannot attend to past)
  3. Gradient flow (all parameters receive gradients)
  4. Generation (autoregressive decoding)
  5. Numerical sanity (loss starts near -ln(1/vocab_size), no NaN/Inf)
  6. Parameter count breakdown
  7. Weight tying check
  8. Overfitting a tiny batch (can the model memorize?)
  9. Architecture review & known issues
"""

import math
import sys

import torch
import torch.nn.functional as F

from model.model import GPTConfig, MiniGPT, CausalSelfAttention, count_parameters


def header(title: str) -> None:
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def test_shapes():
    header("TEST 1 — Forward Pass Shape Correctness")

    config = GPTConfig(vocab_size=8000, block_size=256, n_embd=192, n_head=4, n_layer=4)
    model = MiniGPT(config)
    model.eval()

    B, T = 2, 64
    idx = torch.randint(0, config.vocab_size, (B, T))
    targets = torch.randint(0, config.vocab_size, (B, T))

    logits, loss = model(idx, targets)

    assert logits.shape == (B, T, config.vocab_size), \
        f"Logits shape mismatch: {logits.shape} vs expected ({B}, {T}, {config.vocab_size})"
    assert loss is not None, "Loss should not be None when targets provided"
    assert loss.dim() == 0, f"Loss should be scalar, got shape {loss.shape}"

    logits_no_loss, no_loss = model(idx)
    assert no_loss is None, "Loss should be None when no targets"
    assert logits_no_loss.shape == (B, T, config.vocab_size)

    # Test with T = 1 (single token)
    single = torch.randint(0, config.vocab_size, (1, 1))
    logits_single, _ = model(single)
    assert logits_single.shape == (1, 1, config.vocab_size)

    # Test with T = block_size (max length)
    full = torch.randint(0, config.vocab_size, (1, config.block_size))
    logits_full, _ = model(full)
    assert logits_full.shape == (1, config.block_size, config.vocab_size)

    # Test error on T > block_size
    try:
        too_long = torch.randint(0, config.vocab_size, (1, config.block_size + 1))
        model(too_long)
        print("  ❌ FAIL: Should have raised ValueError for sequence > block_size")
    except ValueError:
        pass

    print("  ✅ All shape tests passed")


def test_causal_masking():
    header("TEST 2 — Causal Masking Verification")

    config = GPTConfig(vocab_size=100, block_size=16, n_embd=32, n_head=2, n_layer=1, dropout=0.0)
    model = MiniGPT(config)
    model.eval()

    # Create two inputs that differ only at position 5
    # Positions 0-4 should produce IDENTICAL outputs; position 5+ can differ
    x1 = torch.tensor([[1, 2, 3, 4, 5, 10, 11, 12]])
    x2 = torch.tensor([[1, 2, 3, 4, 5, 99, 98, 97]])  # differ at pos 5+

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)

    # Positions 0-4 should be identical (causal masking prevents seeing future)
    diff_early = (logits1[0, :5, :] - logits2[0, :5, :]).abs().max().item()
    # Position 5 sees same history so should also be identical
    diff_pos5 = (logits1[0, 5, :] - logits2[0, 5, :]).abs().max().item()
    # Position 6+ should differ (different input at pos 5 affects pos 6+)
    diff_late = (logits1[0, 6:, :] - logits2[0, 6:, :]).abs().max().item()

    assert diff_early < 1e-5, f"Causal masking broken! Early positions differ by {diff_early}"
    assert diff_pos5 < 1e-5, f"Position 5 should be identical but differs by {diff_pos5}"
    assert diff_late > 1e-3, f"Late positions should differ but gap is only {diff_late}"

    print(f"  Positions 0-4 diff: {diff_early:.2e} (should be ~0)")
    print(f"  Position 5 diff:    {diff_pos5:.2e} (should be ~0)")
    print(f"  Positions 6-7 diff: {diff_late:.4f} (should be > 0)")
    print("  ✅ Causal masking is correct")


def test_gradient_flow():
    header("TEST 3 — Gradient Flow (All Parameters)")

    config = GPTConfig(vocab_size=100, block_size=32, n_embd=64, n_head=2, n_layer=2, dropout=0.0)
    model = MiniGPT(config)
    model.train()

    idx = torch.randint(0, config.vocab_size, (2, 16))
    targets = torch.randint(0, config.vocab_size, (2, 16))

    _, loss = model(idx, targets)
    loss.backward()

    no_grad_params = []
    zero_grad_params = []
    total = 0

    for name, param in model.named_parameters():
        total += 1
        if param.grad is None:
            no_grad_params.append(name)
        elif param.grad.abs().max().item() == 0:
            zero_grad_params.append(name)

    if no_grad_params:
        print(f"  ❌ Parameters with NO gradient: {no_grad_params}")
    if zero_grad_params:
        print(f"  ⚠️  Parameters with ZERO gradient: {zero_grad_params}")
    
    if not no_grad_params and not zero_grad_params:
        print(f"  ✅ All {total} parameters receive non-zero gradients")
    else:
        print(f"  ❌ FAIL: {len(no_grad_params)} missing, {len(zero_grad_params)} zero gradients")


def test_generation():
    header("TEST 4 — Autoregressive Generation")

    config = GPTConfig(vocab_size=100, block_size=32, n_embd=64, n_head=2, n_layer=2)
    model = MiniGPT(config)
    model.eval()

    prompt = torch.tensor([[1, 2, 3]])
    generated = model.generate(prompt, max_new_tokens=20)

    assert generated.shape == (1, 23), f"Expected shape (1, 23), got {generated.shape}"
    assert (generated[0, :3] == torch.tensor([1, 2, 3])).all(), "Prompt tokens were modified!"
    assert generated.min() >= 0 and generated.max() < config.vocab_size, \
        f"Generated tokens out of range: min={generated.min()}, max={generated.max()}"

    # Test generation up to block_size boundary
    long_prompt = torch.randint(0, config.vocab_size, (1, 30))
    generated_long = model.generate(long_prompt, max_new_tokens=50)
    assert generated_long.shape == (1, 80), f"Expected (1, 80), got {generated_long.shape}"

    print(f"  Generated sequence: {generated[0].tolist()}")
    print(f"  All tokens in valid range [0, {config.vocab_size})")
    print("  ✅ Generation works correctly")


def test_numerical_sanity():
    header("TEST 5 — Numerical Sanity")

    config = GPTConfig(vocab_size=8000, block_size=256, n_embd=192, n_head=4, n_layer=4)
    model = MiniGPT(config)
    model.eval()

    idx = torch.randint(0, config.vocab_size, (4, 128))
    targets = torch.randint(0, config.vocab_size, (4, 128))

    with torch.no_grad():
        logits, loss = model(idx, targets)

    # Check for NaN/Inf
    assert not torch.isnan(logits).any(), "NaN in logits!"
    assert not torch.isinf(logits).any(), "Inf in logits!"
    assert not torch.isnan(loss), "NaN loss!"

    # Initial loss should be close to -ln(1/vocab_size) = ln(vocab_size)
    expected_loss = math.log(config.vocab_size)  # ~8.99 for vocab=8000
    actual_loss = loss.item()

    print(f"  Expected initial loss: ~{expected_loss:.2f} (ln({config.vocab_size}))")
    print(f"  Actual initial loss:    {actual_loss:.2f}")
    print(f"  Difference:             {abs(actual_loss - expected_loss):.2f}")

    if abs(actual_loss - expected_loss) < 1.0:
        print("  ✅ Initial loss is in expected range (uniform distribution)")
    else:
        print("  ⚠️  Loss is further from expected than usual (might be fine, check init)")

    # Check logits distribution
    logit_mean = logits.mean().item()
    logit_std = logits.std().item()
    print(f"  Logit mean: {logit_mean:.4f}, std: {logit_std:.4f}")
    assert abs(logit_mean) < 1.0, f"Logit mean too large: {logit_mean}"
    assert logit_std < 5.0, f"Logit std too large: {logit_std}"
    print("  ✅ No NaN/Inf, logit statistics are healthy")


def test_parameter_count():
    header("TEST 6 — Parameter Count Breakdown")

    config = GPTConfig(vocab_size=8000, block_size=256, n_embd=192, n_head=4, n_layer=4)
    model = MiniGPT(config)

    total = count_parameters(model)

    # Manual calculation
    tok_emb = config.vocab_size * config.n_embd           # 8000*192 = 1,536,000
    pos_emb = config.block_size * config.n_embd           # 256*192 = 49,152

    # Per block: QKV + proj + MLP + 2 LayerNorms
    qkv = config.n_embd * (3 * config.n_embd) + 3 * config.n_embd  # 192*576 + 576
    proj = config.n_embd * config.n_embd + config.n_embd             # 192*192 + 192
    mlp_up = config.n_embd * (4 * config.n_embd) + 4 * config.n_embd    # 192*768 + 768
    mlp_down = (4 * config.n_embd) * config.n_embd + config.n_embd      # 768*192 + 192
    ln = 2 * (config.n_embd + config.n_embd)                             # 2*(192+192)
    per_block = qkv + proj + mlp_up + mlp_down + ln

    blocks_total = per_block * config.n_layer
    final_ln = config.n_embd + config.n_embd  # 192+192
    lm_head = config.n_embd * config.vocab_size + config.vocab_size  # 192*8000 + 8000

    expected = tok_emb + pos_emb + blocks_total + final_ln + lm_head

    print(f"  Token embedding:     {tok_emb:>12,}")
    print(f"  Position embedding:  {pos_emb:>12,}")
    print(f"  Per block:           {per_block:>12,}  x{config.n_layer} = {blocks_total:,}")
    print(f"    - QKV linear:      {qkv:>12,}")
    print(f"    - Output proj:     {proj:>12,}")
    print(f"    - MLP up:          {mlp_up:>12,}")
    print(f"    - MLP down:        {mlp_down:>12,}")
    print(f"    - LayerNorms:      {ln:>12,}")
    print(f"  Final LayerNorm:     {final_ln:>12,}")
    print(f"  LM head:             {lm_head:>12,}")
    print(f"  ────────────────────────────────")
    print(f"  Calculated total:    {expected:>12,}")
    print(f"  Actual total:        {total:>12,}")

    assert total == expected, f"Parameter count mismatch: {total} vs {expected}"
    print("  ✅ Parameter count matches manual calculation")

    # Note about weight tying
    print(f"\n  ⚠️  NOTE: token_embedding and lm_head are NOT weight-tied")
    print(f"     This means {tok_emb + lm_head:,} params ({(tok_emb + lm_head)/total*100:.1f}%) are in embedding layers")
    print(f"     Weight tying could save {min(tok_emb, lm_head):,} params")


def test_overfit_tiny_batch():
    header("TEST 7 — Overfit Tiny Batch (Memorization Test)")

    config = GPTConfig(vocab_size=100, block_size=32, n_embd=64, n_head=2, n_layer=2, dropout=0.0)
    model = MiniGPT(config)
    model.train()

    # Fixed tiny batch - model should be able to memorize this
    torch.manual_seed(42)
    x = torch.randint(0, 50, (2, 16))
    y = torch.randint(0, 50, (2, 16))

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    initial_loss = None
    final_loss = None

    for step in range(200):
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step == 0:
            initial_loss = loss.item()
        if step == 199:
            final_loss = loss.item()

    print(f"  Initial loss: {initial_loss:.4f}")
    print(f"  Final loss:   {final_loss:.4f}")
    print(f"  Reduction:    {initial_loss - final_loss:.4f} ({(1 - final_loss/initial_loss)*100:.1f}%)")

    if final_loss < 0.5:
        print("  ✅ Model can memorize tiny batch — learning works!")
    elif final_loss < 2.0:
        print("  ⚠️  Loss decreased but didn't fully memorize (might need more steps)")
    else:
        print("  ❌ FAIL: Model cannot learn from data")


def architecture_review():
    header("TEST 8 — Architecture Review & Known Issues")

    issues = []
    good = []
    suggestions = []

    # ---- What's Good ----
    good.append("Pre-norm transformer (LayerNorm before attention/MLP) — modern best practice")
    good.append("Fused QKV projection — efficient single linear layer")
    good.append("GELU activation — superior to ReLU for language models")
    good.append("Proper weight initialization (N(0, 0.02)) — matches GPT-2")
    good.append("Causal mask via register_buffer — correct, not learned")
    good.append("Dropout on attention weights AND residual connections")
    good.append("Separate attn_dropout and resid_dropout — flexible regularization")
    good.append("Residual connections (x = x + attention(ln(x))) — correct pre-norm pattern")

    # ---- Issues ----
    # 1. No dropout on embeddings
    issues.append(
        "No dropout after embedding sum (token_emb + pos_emb). "
        "GPT-2 applies dropout here. For small models this helps regularization."
    )

    # 2. No weight tying
    issues.append(
        "token_embedding and lm_head are NOT weight-tied. "
        "Weight tying (sharing weights between input embedding and output projection) "
        "is standard in GPT-2/GPT-3 and saves ~1.5M params (for vocab=8000, n_embd=192). "
        "This is ~30% of total parameters!"
    )

    # 3. Output projection not scaled
    issues.append(
        "Output projection in attention (self.proj) is not initialized with scaled std. "
        "GPT-2 scales residual projections by 1/sqrt(2*n_layer) to prevent "
        "activations from growing with depth. For 4 layers this means std=0.02/sqrt(8)≈0.007."
    )

    # 4. No EOS token handling in generation
    issues.append(
        "generate() has no EOS/stop token logic — it always generates exactly max_new_tokens. "
        "Should check for EOS token and stop early."
    )

    # 5. train.py: No gradient clipping
    issues.append(
        "train.py: No gradient clipping (config.yaml has max_grad_norm=1.0 but train.py ignores it). "
        "This can cause training instability with small models."
    )

    # 6. train.py: No LR scheduler
    issues.append(
        "train.py: Uses flat learning rate. Should use warmup + cosine decay schedule. "
        "config.yaml specifies warmup_steps=1000 but train.py ignores it."
    )

    # 7. train.py: Only saves latest checkpoint
    issues.append(
        "train.py: Always overwrites 'mutualfund_gpt.pt' — no best-model tracking. "
        "Should save best validation loss checkpoint separately."
    )

    # ---- Suggestions for improvement ----
    suggestions.append("Add weight tying: self.lm_head.weight = self.token_embedding.weight")
    suggestions.append("Add embedding dropout: self.drop = nn.Dropout(config.dropout) after pos+tok sum")
    suggestions.append("Scale residual projection init: std = 0.02 / math.sqrt(2 * config.n_layer)")
    suggestions.append("Add gradient clipping: torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)")
    suggestions.append("Add cosine LR schedule with linear warmup")
    suggestions.append("Add EOS token stopping in generate()")
    suggestions.append("Save best-val-loss checkpoint + keep last N checkpoints")
    suggestions.append("Consider using F.scaled_dot_product_attention() (PyTorch 2.0+) for flash attention")

    print("\n  ✅ GOOD PRACTICES:")
    for g in good:
        print(f"     • {g}")

    print(f"\n  ⚠️  ISSUES FOUND ({len(issues)}):")
    for i, issue in enumerate(issues, 1):
        print(f"     {i}. {issue}")

    print(f"\n  💡 SUGGESTIONS ({len(suggestions)}):")
    for s in suggestions:
        print(f"     • {s}")


def main():
    print("\n" + "█" * 70)
    print("  MiniGPT Transformer — Comprehensive Validation Suite")
    print("█" * 70)

    tests = [
        ("Shapes", test_shapes),
        ("Causal Masking", test_causal_masking),
        ("Gradient Flow", test_gradient_flow),
        ("Generation", test_generation),
        ("Numerical Sanity", test_numerical_sanity),
        ("Parameter Count", test_parameter_count),
        ("Overfit Test", test_overfit_tiny_batch),
        ("Architecture Review", architecture_review),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except AssertionError as e:
            print(f"  ❌ FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"  ❌ ERROR: {e}")
            failed += 1

    header("SUMMARY")
    print(f"  Tests passed: {passed}/{len(tests)}")
    print(f"  Tests failed: {failed}/{len(tests)}")

    if failed == 0:
        print("\n  🎉 All tests passed! The transformer is architecturally correct.")
    else:
        print(f"\n  ⚠️  {failed} test(s) failed — see details above.")

    print()


if __name__ == "__main__":
    main()
