# AGENTS.md: rules for Codex workers

## Goal
1. A public website where people give Qwen3-8B a "drug", draw the dose over the answer, and watch the text change live.
2. A drug is a change to the activations while the model writes. There is no training.
3. The research question: do different drugs change different parts of the model, or do they all cause the same damage?
4. Most visitors know nothing about interpretability and must enjoy it without an explanation.
5. Every number, color and sentence about the model must come from a measurement. `mockup.html` is invented: never use its answers or numbers as data.

## Who owns what
| Worker | May change | Sandbox |
|---|---|---|
| `model` | `drugs/`, `tests/` | workspace-write |
| `page` | `web/` | workspace-write |
| `review` | nothing, it only reports | read-only |

The lead (Claude) owns everything else. All work ends up on `main`. There are no long-lived branches, and two writing workers run at the same time only if their folders do not overlap.

## Rules
- Change only the files you own. Do not change `docs/run_format.md`.
- Do not use the GPU, download models or install packages. Write tests that run on the CPU with a tiny random Qwen3 model made from a small config (`tests/conftest.py`).
- Do not commit. End with a report: what changed, how to test it, what you are unsure about.
- Do not add features. Do not invent results.

## Traps
- **Attention drugs need eager attention.** With SDPA there are no scores to change.
- **Batch rows:** a drug must change its own row only. The normal and shadow rows stay normal.
- **Different lengths:** rows finish at different times. A finished row must not change the others.
- **Chat template:** `add_generation_prompt=True, enable_thinking=False`. Never show the empty think block.
- **Heads** are separate only in the input of `o_proj`, not in its output.
- **Layer numbers:** 0-35 in code and data, 1-36 on the page.
- **Decoding:** greedy in all tests.
- **Repetition:** at high doses every drug may repeat one word. Then the maps look alike because the text is alike. Compare drugs at the same effect size.
- **Rounding:** compute norms and scores in fp32. bf16 can swallow very small pushes.
- **Off by one:** new token 0 is chosen by the sober model. Step `i` reads token `i` and chooses token `i + 1`. In `drugs/engine.py`, `dose[i]` belongs to the step that reads token `i`. In `docs/run_format.md`, row `i` is the step that chose token `i`. `paint_to_dose` makes that shift.
- **`change` is not cause.** It includes effects passed on from earlier layers. Only a repair shows what matters.
