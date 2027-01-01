# Task 005 — Read-only review

**I found two serious numerical errors that can produce misleading public evidence.** Both are reproducible on CPU in bf16. All 196 existing engine, recipe and part-test cases passed.

No files changed. No GPU, downloads or installations used.

## Serious

### 1. A repair that changes nothing can report 10% negative recovery

`drugs/engine.py:153–162, 220–228`

The repaired row projects through `W.float() @ val.float()`. The drugged row uses the ordinary bf16 `down_proj`. Their numerical difference gets counted as a repair effect.

**Reproduced** with `tiny(torch.bfloat16)`, the standard prompt, dose 1, word index 1, and this layer-0 `add` block.

```python
neurons = [57, 44, 64, 40]
amount = 0.6616427302360535
```

Repair neuron 95 in layer 0. Its value already equals the shadow's value. The intended correction is exactly zero.

| Measurement | Result |
|---|---:|
| Sober word | 117 |
| Drugged word | 89 |
| Sober gap | −0.084625 |
| Drugged gap | 0.033685 |
| Repaired gap | 0.045742 |
| Expected `back` | 0 |
| Actual `back` | **−0.101902** |

The projection difference was only `0.000061` in its largest component. Subsequent layers amplified it. I reproduced the same recovery error with 32 repairs.

There are two related failures.

- Adding 400 to neurons 0–63 and repairing all 64 left a nonzero `injected` of `0.000488` and a maximum score error of `0.0234375`.
- With the first recipe, repairing every neuron of layer 1 gave `back = −0.272820`. Repairing its MLP gave `−0.236696`.

**Smallest fix:** For neuron-returning drugs, replace the selected entries in the actual neuron vector with the shadow entries **before** the ordinary `down_proj`. Use the same projection path and batch shape for repaired and unrepaired vectors. Compute `dm` against the equivalently repaired pre-drug vector. Preserve independent `"out"` pushes separately.

This also avoids subtracting large, almost equal projections.

### 2. Different chosen words can produce `NaN` recovery

`drugs/part_test.py:65–81`

The word selection uses bf16 logits. The gaps use a finer fp32 calculation. These can disagree about which word wins.

**Reproduced** with a synthetic bf16 final state and linear head.

| Row | Word 0, fp32 | Word 1, fp32 | bf16 winner | fp32 gap |
|---|---:|---:|---:|---:|
| Sober | 20 | 20.03125 | 0, by tie | 0.03125 |
| Drugged | 20.046875 | 20.078125 | 1 | 0.03125 |

Both word checks pass. The denominator is zero. An empty repair returns `back = NaN`.

A small nonzero denominator has the same underlying problem. A gap error of `0.001` divided by a separation of `0.0001` changes `back` by 10.

**Smallest fix:** Reject comparisons unless both gaps are finite, the sober gap is negative, the drugged gap is positive, and their separation exceeds the measured numerical uncertainty. Reject bf16 ties involving the compared words. Keep the recorded greedy choice and the finer gap calculation. Do not clamp `back` to `[0, 1]`, since genuine negative recovery and overshoot are possible.

## Medium

### 3. Later batches can use the wrong baseline

`drugs/part_test.py:53–81`

Only the first batch validates the two words and records their gaps. Later batches reuse those numbers even when their batch shape changes.

**Reproduced** with 33 empty repairs, `batch=32`, and the first recipe above. The two batches gave drugged gaps of `0.0336854607` and `0.0336854756`. An empty repair acquired a nonzero `back` of `1.26e-7`.

That particular CPU error is tiny. The same code would silently accept a changed winner in the final batch. The project already recognizes this bf16 risk in `docs/run_format.md:46`.

**Smallest fix:** Pad the last batch with unreported empty repairs to keep the shape constant. Check both baseline winners and gaps in every batch. Reject inconsistent comparisons.

### 4. Random `scale` controls can be thousands of times weaker

`drugs/recipe.py:137–140`, `drugs/engine.py:194–197`

**Reproduced** on the tiny bf16 model at the first answer step, scaling layer-0 neuron 5 by 20. Seed 70 selected neuron 66.

| Row | Measured MLP push length |
|---|---:|
| Original neuron | 10.012596 |
| Random neuron | 0.004734 |
| Engine twin | 10.013470 |

The random control was about **2,115 times weaker**.

`other_neurons` correctly implements Task 002's same-multiplier control. That answers whether a random neuron responds similarly to the same multiplier. It cannot establish that the selected neuron matters more than an equally strong disturbance.

**Smallest fix:** Keep the existing random control. For equal-length claims, use the existing twin and verify measured push lengths. For an exact match to the original row's push after the rows diverge, use the existing `placebo_of` mechanism. The twin follows its own evolving state.

The same qualification applies to muted heads. For `add`, the individual theoretical vector lengths match, but the sum of several vectors can have a different length because their directions differ.

### 5. Mixed random repair sets can undo their own matching

`drugs/part_test.py:95–110`

The groups are sampled independently. Tuple disjointness does not guarantee that the effective interventions are disjoint.

**Reproduced** with production dimensions.

```python
test = {("layer", 0), ("part", 1, 32)}
random_like([test], 36, 32, 12288, seed=1)
```

The result contains `("layer", 19)` and `("part", 19, 32)`. The whole-layer repair already includes that MLP. Two distinct interventions became one.

Seed 26 instead selects layer 1, which includes the original MLP target.

**Smallest fix:** Exclude whole-layer selections that cover original or already selected smaller parts, and exclude MLP selections that cover original or selected neurons. Reject impossible matches.

### 6. The neuron projection loop is unnecessarily expensive

`drugs/engine.py:149–162, 220–228`

Each repaired drugged row can convert an entire `4096 × 12288` weight matrix to fp32 independently.

| Work | Estimated size |
|---|---:|
| One bf16 projection matrix | 96 MiB |
| One fp32 conversion | 192 MiB |
| 32 repairs in one affected layer | 6 GiB of converted tensors per step |
| 299 such steps in `"always"` | 1.75 TiB of cumulative conversions |

These are cumulative allocations, not simultaneous resident memory. The serial per-row projections also repeatedly read the same weights.

**Smallest fix:** Batch the patched neuron vectors through the ordinary `down_proj` as in finding 1. If the fp32 approach remains temporarily, convert the matrix once per affected layer and step.

### 7. Valid maximum-size controls can be extremely slow to construct

`drugs/recipe.py:119–136`

A valid recipe can contain 640 different `add` neurons. For difficult near-limit matches, the nested search repeatedly computes individual column norms and converts GPU scalar comparisons to Python booleans.

A near-limit recipe with few eligible replacement columns can require millions of candidate checks. This is bounded, but potentially very slow.

**Smallest fix:** Compute the column norms once per affected layer in fp32, transfer the norm vector to CPU once, and perform the existing seeded matching there.

## Small

### 8. Invalid repair indices can silently measure another neuron

`drugs/part_test.py:9–21`, `drugs/engine.py:153–159`

**Reproduced** on the tiny model.

- Neuron `-1` measured neuron 95.
- Layer 6 silently produced an empty repair.
- Neuron 96 raised `IndexError`.

On Qwen3-8B, `-1` would select neuron 12287.

**Smallest fix:** Validate tuple lengths, integer types and bounds against the engine configuration before starting the replay. Raise `ValueError` for malformed selections.

### 9. Reading recipes fail on prompts with no visitor tokens

`drugs/recipe.py:144–146`, `drugs/engine.py:271–274`

A valid `when="both"` recipe with `kinds=[FIRST, TEMPLATE, TEMPLATE]` raises `ValueError: 2 is not in list`.

**Smallest fix:** Reject prompts with no visitor tokens before constructing reading doses, with a plain error message.

## Memory assessment

**The requested workload appears to fit in 24 GB.** This is a calculation, not a GPU measurement.

Assuming eight KV heads of width 128, 36 layers, 300 positions and bf16 storage:

| Allocation | Estimated memory |
|---|---:|
| Model, supplied figure | 16.4 GB |
| K/V for 32 total rows | 1.32 GiB |
| K/V for 32 repairs plus two baselines | 1.40 GiB |
| Saved two-row prefix | 84 MiB |
| Old and replacement caches during batch copying, including prefix | 2.88 GiB |
| Expanded attention keys and values at 300 positions | 159 MiB |
| One fp32 MLP weight conversion | 192 MiB |

There appears to be adequate headroom for these tensors, although allocator fragmentation, CUDA workspaces and actual peak memory remain unverified.

`"here"` correctly avoids repeated prefix computation. `"always"` necessarily replays the prefix for every batch. The repeated projection conversions and per-row work are the larger performance concern.

## What I checked and found right

- **Cached replay:** I compared the saved-and-expanded K/V tensors against independent full replays. K, V, positions, token kinds, frozen input tokens and doses matched exactly in the CPU bf16 cases, including reading doses and a short final batch.
- **Cache independence:** `index_select` allocates writable copies. The final step does not mutate the saved prefix.
- **Shadow:** Row 0 receives the sober cache. Drug and repair rows receive the drugged cache. All read the same frozen answer.
- **Timing:** `prefix` executes steps through `i-2`. The final step reads `tokens[i-1]` with `dose[i-1]` and chooses word `i`. The `i=1` boundary is correct.
- **Reading:** `"always"` enables repairs during prompt processing when `read_dose` is supplied. `"here"` leaves the prompt and earlier answer steps unrepaired.
- **Isolation:** The standard three-row run keeps rows 0 and 2 sober. Dose zero remains exact. I found no cross-row mutation in the recipe hooks.
- **Precedence:** Whole-layer and whole-MLP repairs override neuron repairs. The shadow and placebo assertions include the new repair field.
- **Recipe validation:** The validator rejects wrong keys, booleans masquerading as numbers, duplicates, invalid ranges, infinities, NaNs and excessive sizes. Maximum-size activation-hook probes at `add=400`, `scale=20` and `scale=-10` remained finite. I found no validated JSON recipe that independently causes an unbounded loop or NaN under valid doses and ordinary finite model activations.
- **Random controls:** Same-kind selections exclude originals, avoid repeats and use seeded generators without perturbing global RNG state. The individual `add` length calculation and amount-limit checks are correct.

## Verification

Ran the following with bytecode and pytest cache writes disabled.

```sh
TORCHINDUCTOR_CACHE_DIR=/tmp HF_HUB_OFFLINE=1 \
.venv/bin/python -B -m pytest -s -p no:cacheprovider -q -x \
  tests/test_engine.py tests/test_recipe.py tests/test_part_test.py
```

**196 passed.** Additional in-memory CPU probes reproduced the numerical and control failures above.

I would hold publication of neuron-level recovery scores until findings 1 and 2 are fixed. The measured errors establish that the current method can attribute a numerical difference to a neuron that was never changed. Their frequency and magnitude on the actual Qwen3-8B GPU remain unknown.