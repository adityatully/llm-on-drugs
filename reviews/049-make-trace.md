**Verdict: fix the decision rules before spending the GPU run.** The core math looks sound. The biggest risks are misleading passes and losing otherwise valid traces.

Line numbers below refer to `scripts/make_trace_test.py` unless another file is named.

### 1. Can it fool us?

- **Certain, lines 42–63, 118–130, 265–271.** I reproduced a “making drugs works” pass using synthetic answers consisting solely of “la la”, “rich tea” and “remember”. Short nonsense escapes the repetition check. Broken controls also make winning easier. Require readable answers on both sides of each comparison and manually verify the winning themes.
- **Certain, lines 133–136, 179–188, 281–283.** Six successful old-drug cases, six failures and four unmeasured cases pass B even if every neuron trace fails. Halfway recovery can still leave the drugged token winning, or select a third token. Require demonstrated success among neuron cases and use the existing `ten_gives_sober_word` when claiming word recovery.
- **Certain, lines 148–176.** The most surprising token can be punctuation, a fragment or part of a loop. Only five candidates are tried. An unusable `always` replay discards a valid `here` result even though only `here` decides B. Exclude broken answers, inspect the selected tokens and make `always` optional.
- **Certain, lines 154–159; `drugs/part_test.py:110–135`.** Heads are fairly matched within layers. MLPs are drawn across depth, so late suspects can beat early controls simply because of location. Match depth approximately. With ten banned layers and ten MLP suspects, only about three of 2,000 draws are expected to survive. Sample directly from eligible layers.
- **Certain, lines 145–178, 293.** Own MLPs are correctly excluded from suspects, random sets, best ten and ranks. Including them in the full scan and all-parts check is correct. Surprise and `change[i-1]` align correctly (`engine.py:320–329`).

### 2. Math

- **Certain, lines 66–115, 263–264, 284–294.** J orientation, gain, residual indexing, individual push lengths and `size/0.9` are correct. Old drugs correctly use 0.8 times configured strength with sober reading. The unembedding mean includes 267 padding rows. Restrict it to `len(tok)`.
- **Certain, `drugs/recipe.py:109–147`.** Random neurons match layers and individual lengths, but aligned neurons can produce a larger combined push than random ones. Describe the size as a per-neuron budget and compare measured effects before attributing success to direction.

### 3. Real-model risks

- **Certain, line 306; `score_checkable.py:21–25`.** The recorded sober countdown takes 62 tokens (`results/step1/answers.json:69`). I verified that truncating it at 48 yields `None`, which passes `!= 0`. Allow enough countdown tokens and require `== 1`.
- **Likely, lines 226–239, 324–326.** Cached tokenizer verified: 151,669 entries and one-token variants for every target. Lens loading should work for a standard tensor ZIP checkpoint. Preflight the actual file and all recipe amounts. Above 400 aborts construction (`recipe.py:53–56`). Reject infeasible candidates before selection.
- **Likely, lines 100–105; `engine.py:97–98`.** 24 GB should suffice. Measured baseline is 16.47 GB, transient fp32 head 2.49 GB, largest KV cache approximately 0.42 GB. Dtypes look correct. Chunk readout if necessary.
- **Certain, lines 174–189, 266–272.** Nonfinite trace changes can reach strict JSON serialization. Reject them before ranking. The tiny test bypasses strict checks and separation (`tests/test_make_trace.py:84–97`).

### 4. Time

**Likely 15–30 minutes, potentially over 40 with retries.** `results/speed_test.json:41–68` gives 79–105 ms/step for small batches. Step 1 took 1,163 seconds for roughly 4,500 batched steps. Budget about 1,050 A steps, 608 scan batches and repeated prefixes. Cut `always` first, then exhaustive individual scans. Neither decides B.

### 5. Interruption

**Certain.** JSON replacements are atomic (`first_test.py:18–24`). Markdown rewrites at 274 and 299 can truncate. Use temporary-file replacement there too. Completed batches survive, unfinished work and final summaries may be absent.

No files changed. No GPU used. The actual lens and GPU runtime remain unverified.