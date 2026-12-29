**Do not run on the shared GPU under an absolute-priority requirement.** The current safeguards cannot guarantee it.

1. **Critical — `sober_check.py:23–40`.** A priority job starting immediately after a poll can OOM while your 16.4 GB model remains resident. Smaller jobs can suffer contention. Polling takes at least a second between checks, and `nvidia-smi` can take 20 seconds to time out. Use an exclusive scheduler reservation coordinated with the priority project.

2. **Critical — `sober_check.py:37–39`.** A broken stdout pipe raises `BrokenPipeError` before `_exit`, killing only the watchdog. A blocked pipe can stall it indefinitely. Reproduced with mocked output. Remove synchronous logging before termination.

3. **High — `first_test.py:26–28,40,124`.** `_exit` during `write_text` can leave an empty report, destroying previously completed results. Calibration and setup have the same vulnerability. Write temporary files, flush, fsync and atomically replace. Use distinct run directories.

4. **High — `first_test.py:46–75`.** Reference scores use forced tokens and exclude the first prediction. A broken live decoder can pass. The historical comparison checks Transformers against itself, accepts empty prefixes, and ignores the unresolved question 4 prerequisite (`docs/questions.md:3`). Compare live normal token IDs directly against generation, including EOS. Validate the baseline before running.

5. **High — `first_test.py:73–102`, `engine.py:257–267`.** An inactive drug produces zero repair gap and zero placebo mismatch. A placebo identical to the drug also passes the length check. Reproduced zero mismatch with spurious injections. Require measurable drug effects, independent placebo directions, zero-target checks and isolated repairs. Test every drug at zero and repeat seeds.

6. **High — `calibrate.py:45–61`, `first_test.py:42–44,62–86`.** Reproduced acceptance of NaN neutral calibration and a reported maximum KL of zero despite a NaN row. Reversed held-out moods also cannot fail execution. Require finite tensors, explicit acceptance thresholds, strict JSON and nonzero failure exits.

7. **Medium — `first_test.py:107`, `engine.py:278–280`.** Peak allocated memory excludes allocator reservations and CUDA overhead. Stacking retained comparison logits alone temporarily occupies approximately 146 MB. Offload scores incrementally and report reserved and device-level peaks.

**Verification:** Static review and isolated CPU probes. No definite CUDA device/dtype mismatch found. GPU contention, numerical divergence and actual peak memory remain unmeasured.