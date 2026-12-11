# Experiment log

One entry per experiment: date, what changed, configuration, results (loss) and listening notes.

---

## 2026-12-11 — First training runs (CPU, tiny preset)
- **Change:** first version of `train.py` and the hand-written Transformer.
- **Configuration:** tiny preset (2 layers, 4 heads, 128 dims, block 256, 0.46M params), batch 16, peak lr 1e-3, warmup 100, cosine to 3e-5, dropout 0.1, Groove MIDI Dataset (REMI drum tokens).
- **Results:**
  - Overfit one fixed batch (300 steps, dropout 0): loss 5.45 → 0.003. Training loop and gradients OK.
  - Real run, 600 steps (~7 min on CPU): val loss 5.44 → 2.17. Resumed from checkpoint to step 650: val 2.17.
  - Val loss is below train loss: dropout is active when measuring train loss, not in evaluation.
- **Listening:** not yet (needs `generate.py`).
- **Conclusion / next step:** pipeline works end to end. Next: sampling + `generate.py`, then a real run on Colab.

---

## 2026-12-11 — Colab T4 speed check (free tier, via Colab CLI from WSL)
- **Change:** first run on Google Colab, driven with the Colab CLI (`colab new --gpu T4`, `colab upload`, `colab exec`). Free account, 0 compute units: the T4 was granted.
- **Configuration:** 60 steps per preset, batch 32, block 512, fp16 autocast. PyTorch 2.14.1+cu130 on the VM.
- **Results:**
  - small (10.9M params): ~0.26 s/step → ~64k tokens/s (~85x the laptop CPU). One pass over the train set (1M tokens) ≈ 16 s.
  - default (25.6M params): ~0.46 s/step → ~35k tokens/s (~100x the laptop CPU). One pass ≈ 28 s.
  - Val loss after 60 steps: small 2.91, default 2.82 (warmup not finished; not comparable to real runs).
- **Listening:** —
- **Conclusion / next step:** speed is not the bottleneck; data is. A 5,000-step run sees ~80 passes over the train set, so overfitting must be watched closely through the validation loss.

---

<!-- Template
## YYYY-MM-DD — short title
- **Change:**
- **Configuration:**
- **Results:**
- **Listening:**
- **Conclusion / next step:**
-->
