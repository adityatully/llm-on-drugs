# Task 026: design a test that can prove a drug wrong

Read only. Your final message is the report. Change no files, no GPU, no downloads, no installs. Do not read other reports on this task.

**Goal.** We have no drug proven to do what its name promises. Design one behaviour test per drug: Stimulant, Hallucinogen, Deliriant, Euphoric, Amnesia. The Placebo is a control, not a sixth drug.

**Read first:** `AGENTS.md`, `docs/drugs.md`, `docs/requirements.md` (what counts as a drug), `docs/new_drugs.md` (Amnesia), `drugs/mechanisms.py`, `drugs/amnesia.py`, `drugs/engine.py`, `drugs/calibrate.py`, `scripts/amnesia_test.py`, `scripts/step2_placebo.py`, `scripts/echo_test.py`, `docs/candidates.md` (Echo looked good in a screening and failed the real test), `notes/2026-12-30_log.md`, `notes/2027-01-02_log.md`.

**For each drug give:**
1. The promise in one plain sentence, from the brain effect of the drug class and from what the code really does. If the code cannot plausibly cause that effect, say so. Do not invent a promise to save a name.
2. A prediction that could fail, with its direction, and what would be seen if it were only general damage.
3. The questions or texts: at least 20 new ones, written out in full, or an exact rule that makes them. Not ones already used in this repo.
4. One main score, computed by code where possible. If a reader is needed, it must be blind, and say how.
5. The control: the same rule with random directions or matched random parts, several seeds. Compare at equal effect size (KL on the same text), not at equal dose. Say what to do when no control matches.
6. The pass rule, fixed before the run: unit of analysis, test, threshold, how five drugs are corrected for, what counts as broken text, and what "not enough data" looks like.

**Also give:** checks with a known answer that run before results, which strengths are chosen on which separate questions, the number of generated tokens and a GPU time estimate (about 0.096 s per token for a batch of 3; 24 GB card, 16.4 GB model; the whole test should fit in 60 minutes), and the three ways this test is most likely to fool us.

Separate facts from guesses. Cite a paper only if you opened it, with its link. Plain short English, at most 1,800 words without the question lists.
