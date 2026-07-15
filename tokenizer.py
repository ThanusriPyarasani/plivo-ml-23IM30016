"""BPE tokenizer with byte-level fallback.

Trained on train_corpus.txt only. Guarantees lossless round-trip:
  decode(encode(text)) == text  for all valid UTF-8 text.

Interface (required by train.py and evaluate.py):
  load(path=None) -> tokenizer with:
    .encode(str)  -> list[int]
    .decode(list[int]) -> str
    .vocab_size   -> int
  BPETokenizer.save(path) -- saves merge table to JSON
  train_bpe(text, vocab_size) -- trains BPE on text, returns (merges, id2bytes)
"""
import os
import json
from collections import Counter


# ──────────────────────────────────────────────────────────────────────────────
# BPE Training (flat sequence, greedy pair merge)
# ──────────────────────────────────────────────────────────────────────────────

def train_bpe(text, vocab_size):
    """Train BPE on raw UTF-8 text using flat greedy merging.

    Args:
        text (str): Training corpus text.
        vocab_size (int): Target vocabulary size (must be > 256).

    Returns:
        merges (list of tuple): Merge rules in application order.
                                Merge i produces token id 256 + i.
        id2bytes (dict): Mapping {token_id: bytes} for all ids 0..vocab_size-1.
    """
    assert vocab_size > 256, "vocab_size must be > 256 (byte base vocabulary)"
    n_merges = vocab_size - 256

    # Start with raw UTF-8 bytes as integer list
    ids = list(text.encode("utf-8"))
    print(f"  BPE training: {len(ids):,} bytes, targeting {n_merges} merges")

    # Base vocabulary: 256 single-byte tokens
    id2bytes = {i: bytes([i]) for i in range(256)}
    merges = []

    for step in range(n_merges):
        if len(ids) < 2:
            break

        # Count all adjacent pairs in one pass
        counts = {}
        prev = ids[0]
        for cur in ids[1:]:
            key = (prev, cur)
            counts[key] = counts.get(key, 0) + 1
            prev = cur

        if not counts:
            break

        # Most frequent pair becomes the new token
        best = max(counts, key=counts.__getitem__)
        new_id = 256 + step
        id2bytes[new_id] = id2bytes[best[0]] + id2bytes[best[1]]
        merges.append(best)

        # Replace every occurrence of best pair in ids
        new_ids = []
        i = 0
        a, b = best
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                new_ids.append(new_id)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        ids = new_ids

        if (step + 1) % 64 == 0:
            ratio = len(ids) / len(text.encode("utf-8"))
            print(
                f"  merge {step + 1:4d}/{n_merges}: "
                f"repr={id2bytes[new_id][:16]!r:<22} "
                f"freq={counts[best]:>7,}  "
                f"seq_len={len(ids):,}  ratio={ratio:.3f}"
            )

    final_ratio = len(ids) / len(text.encode("utf-8"))
    print(
        f"  BPE complete. Tokens: {len(ids):,}  "
        f"Compression: {1/final_ratio:.2f}x  "
        f"(bytes/token: {len(text.encode('utf-8'))/len(ids):.2f})"
    )
    return merges, id2bytes


# ──────────────────────────────────────────────────────────────────────────────
# BPE Tokenizer
# ──────────────────────────────────────────────────────────────────────────────

class BPETokenizer:
    """Byte-Pair Encoding tokenizer. Always lossless.

    Token IDs 0-255: single bytes (byte fallback).
    Token IDs 256+:  merged subword units learned from corpus.
    """

    def __init__(self, merges, id2bytes):
        # Normalise types: keys must be int, values must be bytes
        self.id2bytes = {
            int(k): (v if isinstance(v, bytes) else bytes(v))
            for k, v in id2bytes.items()
        }
        self.vocab_size = len(id2bytes)
        # Pre-built ordered list for O(n_merges * n_tokens) encoding
        self._merges = [(tuple(m), 256 + i) for i, m in enumerate(merges)]

    def encode(self, text):
        """Encode UTF-8 string -> list[int]. Never raises for valid UTF-8."""
        ids = list(text.encode("utf-8"))
        # Apply each merge rule in training order (greedy left-to-right)
        for (a, b), new_id in self._merges:
            if len(ids) < 2:
                break
            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids
        return ids

    def decode(self, ids):
        """Decode list[int] -> UTF-8 str. Lossless: no replacement characters."""
        return b"".join(self.id2bytes[i] for i in ids).decode("utf-8")

    def save(self, path):
        """Serialise to JSON. Load with load(path) or load() using default path."""
        data = {
            "type": "bpe",
            "vocab_size": self.vocab_size,
            "merges": [[int(a), int(b)] for (a, b), _ in self._merges],
            "id2bytes": {str(k): list(v) for k, v in self.id2bytes.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"))


# ──────────────────────────────────────────────────────────────────────────────
# Byte fallback tokenizer (used when no BPE data is found)
# ──────────────────────────────────────────────────────────────────────────────

class ByteTokenizer:
    """Raw UTF-8 bytes tokenizer. vocab=256. Always available as fallback."""

    vocab_size = 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"type": "byte"}, f)


# ──────────────────────────────────────────────────────────────────────────────
# load() — the only function called externally (by train.py and evaluate.py)
# ──────────────────────────────────────────────────────────────────────────────

# Default file path relative to this module (safe for cwd-independent loading)
_DATA_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "tokenizer_data.json"
)


def load(path=None):
    """Return the active tokenizer.

    Tries to load the saved BPE data from tokenizer_data.json (or path).
    Falls back to ByteTokenizer if no saved data is found.
    Called with NO arguments by evaluate.py and train.py.
    """
    tok_path = path or _DATA_FILE
    if os.path.exists(tok_path):
        with open(tok_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("type") == "bpe":
            id2bytes = {int(k): bytes(v) for k, v in data["id2bytes"].items()}
            merges = [tuple(m) for m in data["merges"]]
            return BPETokenizer(merges, id2bytes)
    # No saved BPE data — fall back to byte tokenizer
    return ByteTokenizer()
