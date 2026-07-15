# RUNLOG — LLM 2,000-Step Speedrun

Every experiment entry follows this format:
- **Hypothesis**: What I expect to happen and why
- **Modification**: Exact change made (file + what changed)
- **Expected BPB**: Quantitative prediction
- **Actual BPB**: Result from evaluate.py on dev_eval.txt
- **Observations**: What the loss curve / BPB told us
- **Conclusion**: Keep / revert / investigate further

---

## E0 — Baseline (original starter code, no changes)

**Hypothesis**: The starter code with byte tokenizer (vocab=256), 4-layer GPT, constant LR=3e-4, Adam, batch=8, block=128 will establish a reference BPB. Expected ~2.0–2.3 BPB based on typical small-model performance.

**Modification**: None. Running original train.py/model.py/tokenizer.py as shipped.

**Command**:
```
python train.py --data ../data/train_corpus.txt --steps 2000 --out ckpt_e0.pt
python evaluate.py --checkpoint ckpt_e0.pt --text_file ../data/dev_eval.txt
```

**Expected BPB**: ~2.0–2.3

**Actual BPB**: *(running...)*

**Observations**: *(to be filled after run)*

**Conclusion**: *(to be filled after run)*

---

## E1 — All improvements combined (BPE + Architecture + Training)

**Hypothesis**: Combining BPE tokenizer (vocab=512), improved architecture (RoPE, RMSNorm, SwiGLU, weight tying, scaled init), and better training (AdamW, cosine LR, warmup, grad clip, batch=32, block=256) should produce large BPB improvement. Expected ~0.3–0.6 BPB reduction from baseline.

**Modifications**:
- `tokenizer.py`: BPE with vocab=512, byte fallback, trained on corpus
- `model.py`: RoPE, RMSNorm, SwiGLU, weight tying, GPT-2 init, 6 layers
- `train.py`: AdamW, cosine LR (peak=3e-3, min=3e-4), warmup=200, clip=1.0, batch=32

**Command**:
```
python train.py --data ../data/train_corpus.txt --steps 2000 --out ckpt.pt --vocab_size 512
python evaluate.py --checkpoint ckpt.pt --text_file ../data/dev_eval.txt
```

**Expected BPB**: ~1.5–1.8

**Actual BPB**: *(running...)*

**Observations**: *(to be filled)*

**Conclusion**: *(to be filled)*

---

*(Further experiments to be added based on E0 and E1 results)*
