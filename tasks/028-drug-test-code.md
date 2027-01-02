# Task 028: write the drug test

**Goal:** implement `docs/drug_test.md` exactly. Read it first, then `AGENTS.md`, `reviews/052` and `reviews/053` (only for the question lists and details that the document points to), `drugs/engine.py`, `drugs/mechanisms.py`, `drugs/calibrate.py`, `drugs/amnesia.py`, `scripts/amnesia_test.py`, `scripts/echo_test.py`, `scripts/step2_placebo.py`.

**Write the questions first**, by hand where sense matters: 44 hallucinogen rows and 44 euphoric triples must be natural and clear. An independent reader will answer them without the key.

A first, outdated version of `docs/drug_test_questions.json` may exist. Replace it.

**You may create:** `scripts/drug_test.py` (GPU job), `scripts/drug_test_score.py` (pure scoring, no torch), `docs/drug_test_questions.json` (all questions, written out), `tests/test_drug_test.py`. Change no other file. If existing code must change, say so in the report instead.

**Reuse** the existing engine, twin rule, KL matching and GPU guard. Do not write a second version of them. Keep the code small.

**Outputs of the job** in a folder given by `--out`: `setup.json` (model revision, dtype, versions, seeds, chosen strengths and list length), `checks.json`, one `<drug>.json` with every question, part, layout, arm, seed, scale, KL, probabilities and greedy token, and `verdict.json`. Write after each drug, so a stop loses little. `--drug NAME` runs one drug. `--tiny` runs all of it on the tiny random CPU model.

**Tests, CPU only:** known-answer scoring (perfect, reversed, equal, too few questions, broken tokens, failing "should not" part); the three kinds of simulated useless drugs of the document pass at most 1%; one temperature per question; unmatched questions are not wins; prompts contain the right fact exactly once and the answer positions rotate; equal token distance for Deliriant; drug acts on the last two forced tokens only; twins, `k = 0`, shuffled and source-blind controls really differ from the drug; `--tiny` from start to end. If the Qwen3-8B tokenizer is in a local cache, check first tokens with it, otherwise say it was not checked. No download.

Use `.venv/bin/python -m pytest`. System Python has the wrong versions.

**Do not:** use the GPU or ssh, install, download, commit, change the rules in the document, or add features. If a rule cannot be implemented or is a mistake, stop that part and explain it in the report. End with: what you made, test output, anything you are unsure about, expected GPU minutes.
