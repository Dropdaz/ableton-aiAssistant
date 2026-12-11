# ableton-aiAssistant

A small symbolic music model (MIDI + device parameters + automation), trained from scratch and connected directly to Ableton Live 12.
Initial focus: techno (hard groove, industrial, hypnotic) and experimental electronic, starting with drums.

This is a learning project: the Transformer is written by hand in PyTorch, no pretrained LLMs involved.
The full specification is in [PROJECT_SPEC.md](PROJECT_SPEC.md).

## Status

- [ ] Phase 1 — Data and tokenization (in progress)
- [ ] Phase 2 — Model with control tokens
- [ ] Phase 3 — Ableton bridge (writing)
- [ ] Phase 4 — Reading and analyzing the set
- [ ] Phase 5 — Native instruments and devices
- [ ] Phase 6 — Generative editing
- [ ] Phase 7 — Automation and effects
- [ ] Phase 8 — Interface and language

## Setup

- Python 3.11+ (developed on 3.13; on Windows use `py` instead of `python`).
- Create a virtual environment: `py -m venv .venv`, then activate it with `.venv\Scripts\Activate.ps1`.

## License

[MIT](LICENSE). Datasets keep their own licenses; see [data/README.md](data/README.md).
