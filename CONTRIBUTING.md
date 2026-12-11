# Contributing

Thanks for your interest in this project. This document explains how the project is built and what a good contribution looks like.

## Goals and philosophy

The project fine-tunes a pretrained music model and connects it to Ableton Live (see [README.md](README.md) and [PROJECT_SPEC.md](PROJECT_SPEC.md)). The goal is the most capable tool possible on a ~€0 budget, which shapes how code is written:

- **Use the best building blocks.** Pretrained models, Hugging Face `transformers` and established libraries are welcome, as long as their licenses are GPL-3.0-compatible (see [License](#license)).
- **Keep the baseline.** The hand-written Transformer in `model/` is the baseline every model change is measured against; keep it working.
- **Explain non-obvious pieces.** A short docstring or PR note on what a piece does and why is worth more than clever code.
- **Small, readable code.** Prefer clarity over abstraction. A few explicit lines beat a clever generic helper.
- **Minimal tests.** Each piece gets small tests that check the properties that matter, such as causality of attention or round-trip accuracy of the tokenizer.
- **Phase by phase.** Work follows the phases in the [roadmap](README.md#roadmap). A phase is finished when its acceptance criteria in [PROJECT_SPEC.md](PROJECT_SPEC.md) are met.
- **Verify before claiming.** If an Ableton API, a library feature or a dataset license has not been checked, say so and check it before building on it.
- **No paid services.** Everything must run on a laptop CPU and on free Google Colab.

## Development setup

Requirements: Python 3.11+ (developed on 3.13), Git. Ableton Live 12 Suite is only needed for the Ableton-related phases.

```powershell
git clone https://github.com/Dropdaz/ableton-aiAssistant.git
cd ableton-aiAssistant
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install "miditok>=3.1" "torch>=2.6" pytest
```

On Linux or macOS, use `python3 -m venv .venv` and `source .venv/bin/activate`.

Then download and tokenize the data as described in the [README quickstart](README.md#quickstart-windows).

## Running tests

```powershell
python -m pytest
```

The tests do not need the dataset: they build small synthetic scores and token streams. Please run them before opening a pull request, and add tests for new behavior.

## Code style

- **English everywhere:** code, comments, docstrings, docs and commit messages.
- Clear names, small functions, short modules.
- Type hints on public functions.
- Comments explain *why*, or the shape of tensors (`(B, T, C)`), not what the next line obviously does.
- New scripts get a module docstring with a usage example, like the existing ones in `data/`, `train.py` and `generate.py`.
- No linter or formatter is configured yet. Follow the style of the surrounding code (PEP 8, 4-space indentation).

## Data

- **Never commit** MIDI files, datasets, tokenized data, checkpoints, generated samples or Ableton sets. `.gitignore` already excludes them.
- Every dataset must be reproducible from a script (for example `data/download.py`).
- Before using a new dataset, **verify its license** and terms of use, and document it in [data/README.md](data/README.md): name, URL, license, allowed use, size and filters applied.
- Keep train / validation / test splits **by piece**, never by fragment, to avoid leakage.

## Experiment log

Record every training experiment in [experiments/LOG.md](experiments/LOG.md) using the template there: date, what changed, configuration, results (loss), listening notes and conclusion. A short honest entry is better than none, including for experiments that did not work.

## Ableton safety rules

Code that talks to Ableton Live must protect the user's work:

- **Never overwrite or delete** existing material. All output goes to **new** tracks or clips, or to a duplicate of the original clip.
- Validate parameters (ranges, existing ids) before calling the Live API, and fail with clear error messages.
- Keep operations undoable (Ctrl+Z in Live) whenever possible.
- Provide a `--dry-run` mode that shows what would be done without touching the set.
- Test on throwaway sets, and save the set before testing.

## Commits

- One logical change per commit.
- Imperative, concise subject line (about 50–70 characters), for example: `Add hand-written Transformer and tests`.
- If useful, a blank line followed by a short body listing the main changes, as in the existing history (`git log`).

## Pull requests

1. Fork the repository and create a feature branch from `main` (for example `feature/sampling-top-p` or `fix/roundtrip-tempo`).
2. Keep the pull request focused on one change.
3. In the description, explain **what** changed, **why**, and **how you tested it**: tests run, commands executed, and for musical changes what you listened to.
4. Make sure `python -m pytest` passes.
5. Update the docs (`README.md`, `data/README.md`, `experiments/LOG.md`) when behavior, data or results change.

## Reporting issues

Open an issue on GitHub with:
- What you expected and what happened.
- The exact command you ran and its full output.
- Your OS, Python version, and for Ableton-related issues your Live version and edition.
- For musical problems, the generation settings (checkpoint, temperature, top-k/top-p, seed). Attach the `.mid` file if it helps.

## License

By contributing, you agree that your contributions are licensed under the [GNU General Public License v3.0 or later](LICENSE) (GPL-3.0-or-later), the license of this project.

Code, models or libraries brought in from elsewhere must have a GPL-3.0-compatible license (for example MIT, BSD or Apache-2.0). Check the license before adding a dependency or reusing code, and mention its origin in the pull request.
