# Task 011 (read only): review the deciding GPU test

Review `scripts/make_trace_test.py` and `tests/test_make_trace.py`. They use `drugs/recipe.py`, `drugs/part_test.py`, `drugs/engine.py` and helpers in `scripts/`. Read the traps in `AGENTS.md` first. The script has never run on the real model. It will get one run of about 30 minutes on a shared GPU, and the result decides what the website becomes. So a wrong number, a crash late in the run, or a rule that can pass for a bad reason is expensive.

Check, with file and line, worst first:
1. **Can it fool us?** Ways "making drugs works" or "tracing works" can be true while the drugs or traces are not interesting, or false although they are. Is the random control fair for the heads, the MLPs and the neurons? Is leaving out the drug's own MLPs done right for suspects, controls and ranks? Is the surprise index right (word i is chosen by step i - 1, `change[i - 1]`)?
2. **Is the math right?** The J-lens score, the gain, the layer number of the residual length, the push length, dose = size / 0.9, the old drugs' dose and reading.
3. **Will it crash or stop wrongly on the real Qwen3-8B?** Tokenizer behaviour (`len(tok)`, one-token words), mmap with `weights_only`, dtypes, GPU memory with 24 GB (37 rows in part A, 35 in part B, fp32 copies of `lm_head`), the amount limit of 400, NaN in `write`, `random_like` running out of layers, a check that fails for a harmless reason.
4. **Time.** Estimate it from the code and from `results/speed_test.json`. What would you cut first if it is over 40 minutes?
5. Is a run that is cut off at any moment still readable?

Say for each point: certain or likely, and the smallest fix. Do not edit anything. Do not propose new features. At most 700 words.
