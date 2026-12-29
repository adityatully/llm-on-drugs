**78 CPU tests passed.** Additional bf16 checks reproduced failures below. CUDA behavior is inferred, not measured. No files changed.

### 005 — Engine

1. **PARTLY** — `engine.py:256–265` measures lengths, but never enforces matching or checks direction. At dose 0.001, 37 nonzero Stimulant pushes vanished.
2. **FIXED** — `engine.py:153–161` clones both baselines. Tests cover both rows and dtypes.
3. **FIXED** — `engine.py:66–68,111` rejects repaired sources and restores attention weights.
4. **FIXED** — `mechanisms.py:72–75` scales actual sober neurons. Identity tests pass in both dtypes.
5. **FIXED** — Drug constructors own seeds. `test_engine.py:96–102` checks repeatability and variation.
6. **FIXED** — `test_engine.py:163–170,185–210` independently checks permutations, shadow replay, KL direction and mass.
7. **FIXED** — `engine.py:38–44,148–158` caches device permutations and tracks active rows in Python.

### 006 — Mechanisms

1. **PARTLY** — `mechanisms.py:139–144` refines twice but optimizes unrounded residuals. Reproduced a zero realized push despite an improving bf16 step.
2. **PARTLY** — `mechanisms.py:126–129` oversamples 200. With 201 tied bf16 logits, fp32 maximum 13.5771 was excluded.
3. **FIXED** — `mechanisms.py:201–207` permutes actual attenuation amounts over positive doses for a supplied fixed answer.
4. **PARTLY** — `mechanisms.py:88–95` uses sober neurons, but cancellation still leaves `even` unmatched.
5. **PARTLY** — `docs/drugs.md:86–88` defines gap units. The cap still precedes rounding.
6. **FIXED** — `calibrate.py:39–40,52` rejects empty retained sequences and invalid separation.
7. **FIXED** — `test_mechanisms.py:103–107` independently checks every centred probability.
8. **PARTLY** — `mechanisms.py:84,268` moves threshold conversion to construction and chunks the mean, but recomputes it per instance. Search still synchronizes.

### NEW regressions

- **High — `engine.py:262–264`** — NaN in either length returns mismatch `0.0`. Reject nonfinite inputs before masking and reduction.
- **High — `engine.py:133–136`** — Fully repaired Euphoric recorded injection 0.686 despite identical shadow scores. Zero repaired residual deltas before recording.
- **Medium — `mechanisms.py:143`** — Scalar indexing produced nine scalar extractions per search, potentially 99 CUDA synchronizations per token. Gather all three indices on-device.
- **Medium — `engine.py:53`** — Reusing an engine with new Stimulant placebo seeds retains approximately 4.5 MiB per seed on Qwen3-8B. Clear or bound the cache.