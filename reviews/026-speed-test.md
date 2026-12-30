- **`scripts/sober_check.py:26–29`, `scripts/first_test.py:171–180`** — The final empty-GPU check is followed by a one-second sleep and imports. The watchdog checks only compute PIDs, so newly occupied memory without a compute PID can slip through. Recheck memory and PIDs immediately before loading.
- **`scripts/speed_test.py:80–81`** — Both memory peaks include model loading and warmup. Call `torch.cuda.reset_peak_memory_stats()` after line 52 to measure warm runs.
- **`scripts/speed_test.py:30–34`** — `first_word_s` measures the first token event, potentially empty or whitespace. An immediate EOS also crashes `seen[0]`. Time the first nonblank piece and explicitly reject empty answers.
- **`scripts/speed_test.py:59–63`** — Both checks can pass with an entirely missing drugged stream. Require nonempty drugged output for every drug request.
- **`scripts/speed_test.py:52–60`** — A timeout, watchdog exit or exception during the first drug loses the completed normal measurement. Checkpoint immediately after each normal request, including warmup.

**NOT OK**