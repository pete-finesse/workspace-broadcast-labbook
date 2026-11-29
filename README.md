# workspace-broadcast-labbook

This is a lab book: the working record of a research project that is still in progress.
It holds every experiment in the order it was run, including the ones that failed a check
or were stopped early. It is not a finished result, and nothing here has been written up.

## The question

*Verbalizable Representations Form a Global Workspace in Language Models* (Gurnee et al.)
reads a model's workspace with the Jacobian lens (J-lens), and reports that MLP blocks
amplify J-lens directions and that a small set of attention heads relays them.

This project asks which model components (MLP neurons, attention heads) amplify, relay
and select that content in open-weight models, and whether those components describe the
workspace better than the lens does.

## Background

- **Lens code and fitted lenses.** [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens),
  pinned by commit in `pyproject.toml`.
- **Bridge questions.** Questions whose answer needs an unstated intermediate fact (a
  "bridge", such as the country a landmark is in). The questions and their scoring are
  copied from the `consulted-bridges` project; each file that holds copied material names
  its source and commit.

## Layout

| Path | What it holds |
|---|---|
| `src/wsb/` | The library: model adapter for GPT-2 and the Qwen models, broadcast measures, hooks, the swap, carrier tracing, the copied bridge questions. |
| `tests/` | Unit tests of the model adapter. |
| `experiments/NNN_name/` | One folder per experiment: its config, run scripts, logs, and `results/<model>/` with the numbers and a `summary.md`. |

Each experiment's config fixes its samples and pass rules before the experiment runs.
Each `summary.md` lists where the run departed from them.

## Experiments

All on Qwen3.5-4B unless the row says otherwise.

| # | Folder | Outcome |
|---|---|---|
| 001 | `broadcast_weights` | The paper's weight measures on Qwen3.5-4B, Qwen3.6-27B and Qwen3-14B. **MLP amplification of J-lens directions is absent in all three:** the gain peaks at 1.5–2.0 in the band (the paper: about 10) and stays at or below 1.12 in context. **Head relay replicates only on Qwen3-14B**, the one model with standard attention in every layer. |
| 002 | `bridge_carriers` | The saved scores of all 9 questions reproduce. **Negative result:** fitting a direction whose removal makes the answer unlikely finds directions that stop the model answering, not bridges. Stopped after that step. |
| 003 | `swap_tracing` | Swapping the bridge flips the answer in 65% of swaps. In each of the 5 usable questions, 32 MLP neurons in layers 17–31 carry most of the flip. The sets are not shared: any two questions have at most 2 neurons in common. |
| 004 | `content_and_answer` | **Stopped at its first gate:** 2 of 5 questions pass (rule: 4). The three failures are by narrow margins. |
| 005 | `forwarding_controls` | Content injected at the clue reaches the answer tokens. Directions the lens does not read as words travel 1.5–10 times less than word directions at the same dose. What is forwarded differs by question (specific 1, kind-selective 2, unstable 2). In prompts that do not need the bridge, content still arrives at 26–35% of the main question's value (rule: 50%), so that part is labelled mixed. |
| 006 | `general_channel` | The gate passes (4 of 5 main questions, 3 of 3 bridge-free prompts): word content is forwarded specifically. A shared set of ten attention units carries it on 5 of 5 test prompts, is generic, and carries the real bridges. |
| 007 | `carriers_on_23` | The ten units, fixed as experiment 006 chose them, hold on 15 of 15 usable new questions (necessity 0.51–0.78 against null 95th percentiles of 0.02–0.12). The real bridges depend on them in 14 of 15. They are not word-selective. Whether they would carry content from other positions equally could not be decided by the rule. |

## Where it stands

- The paper's MLP amplification did not replicate on any of the three Qwen models, and
  its head relay only on the one with standard attention.
- On Qwen3.5-4B, a compact, fixed set of attention units moves a clue's content to the
  answer tokens across new questions. The scope so far is three first-letter question
  templates on one model.

## Running it

Python 3.12 or later.

```bash
pip install -e ".[test]"
pytest
```

Each experiment's run script is started from its own folder and takes the stages to run:

```bash
cd experiments/001_broadcast_weights
python run.py --model qwen3.5-4b --stages a1 a2 a1c a3 summary
```

The runs recorded here used one 80 GB GPU.
