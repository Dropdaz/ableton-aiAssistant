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

<!-- Template
## YYYY-MM-DD — short title
- **Change:**
- **Configuration:**
- **Results:**
- **Listening:**
- **Conclusion / next step:**
-->
