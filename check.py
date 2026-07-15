"""Quick sanity check: verify model param count and tokenizer round-trip."""
import sys
sys.path.insert(0, ".")

# Test tokenizer
import tokenizer as tok_mod

# Test ByteTokenizer round-trip
bt = tok_mod.ByteTokenizer()
test = "Hello, world! नमस्ते दुनिया!"
enc = bt.encode(test)
dec = bt.decode(enc)
assert dec == test, f"ByteTokenizer round-trip failed: {dec!r} != {test!r}"
print(f"ByteTokenizer: {len(test.encode('utf-8'))} bytes -> {len(enc)} tokens (1:1)")

# Test model param count with byte vocab
from model import GPT, Config
cfg = Config()
cfg.vocab_size = 256  # byte vocab
model = GPT(cfg)
n = model.n_params()
print(f"\nModel (vocab=256): {n:,} params")

# Test with BPE vocab
cfg2 = Config()
cfg2.vocab_size = 512
model2 = GPT(cfg2)
n2 = model2.n_params()
print(f"Model (vocab=512): {n2:,} params")
assert n2 <= 2_000_000, f"OVER BUDGET: {n2:,} params!"
print(f"Budget OK: {n2:,} <= 2,000,000")

# Test forward pass
import torch
torch.manual_seed(42)
cfg3 = Config()
cfg3.vocab_size = 512
m = GPT(cfg3)
x = torch.randint(0, 512, (2, 32))
y = torch.randint(0, 512, (2, 32))
logits, loss = m(x, y)
print(f"\nForward pass OK: logits={logits.shape}, loss={loss.item():.4f}")

print("\nAll checks passed!")
