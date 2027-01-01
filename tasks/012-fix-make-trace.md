# Task 012: fix the deciding test, and give the GPU guard a second way to look

Files you may change: `scripts/make_trace_test.py`, `tests/test_make_trace.py`, `scripts/sober_check.py`, and a new `tests/test_gpu_guard.py`. Nothing else. No commit, no GPU, no installs. Tests: `.venv/bin/python -m pytest -q tests`. Keep the code short and in the style of the file. Update the text at the top of the script, because it states the rules before the run.

## A. Fix what `reviews/049-make-trace.md` found. These are my decisions:
1. **Readable:** an answer counts only if it is not broken and has at least 8 different words. In rule A, count only pairs (same question and size) where the drug's answer AND its control's answer are readable, and the sober answer has no theme. Numbers stay: theme in at least 4, and at least 3 more than the control. Save the number of pairs, and print the winning answers of each drug first in the report so a person can check them.
2. Theme words: take out `rich`, `pay`, `paid`, `remember\w*`, `ships?`, `sail\w*`.
3. **Rule B:** a trace works if the ten suspects together make the sober word win (`ten_gives_sober_word`) and their `back` beats at least 19 of 20 random sets. "Tracing works" needs at least 12 measured, at least half of them working, and also, among the neuron drugs alone, at least 3 measured and at least half working.
4. **The word:** skip broken answers. The word must contain a letter pair or a digit after decoding, and must not lie inside a repeated part (no 4-gram that occurred before it in the answer). Try up to 8 words.
5. `always` is optional: if it raises, save the reason and keep the `here` result. Run it last.
6. **Random MLPs near in depth:** write a small sampler in this script: for every suspect head a different random head of the same layer that is no suspect (as now), for every suspect MLP another MLP that is no suspect and not banned, drawn from the nearest 8 eligible layers. Without replacement. No rejection loop.
7. Mean of the unembedding only over `len(tok)` rows. Neurons whose amount would pass 400 (for one neuron, or for ten) are left out of the search.
8. The countdown gets 64 new tokens, the open questions 48. The sober countdown must score exactly 1.
9. Non-finite change: not measured, with the reason. No NaN may reach `write`.
10. Markdown through a temporary file and `os.replace`.
11. For every drug and size save the mean KL of drug and control, and print it in the report, so equal strength can be judged.

## B. The guard in `scripts/sober_check.py`
On the GPU machine `nvidia-smi` fails now with "Driver/library version mismatch" (the driver was updated, the machine was not restarted). CUDA works. Keep `nvidia-smi` as the first way. ONLY if it fails with that message, use the second way, which must be as strict:
- `holders()`: pids, other than ours, that have `/dev/nvidia0`, `/dev/nvidiactl` or `/dev/nvidia-uvm` open, read from `/proc/*/fd` (unreadable processes are skipped). Graphical ones (Xorg, gnome-shell) do not count, by name from `/proc/PID/comm`.
- memory: `torch.cuda.mem_get_info()` counts everyone on the card. Before loading: refuse if more than 600 MiB is used (our own empty CUDA context is about 250). While running: others = used - `torch.cuda.memory_reserved()` - the used memory measured before loading. Leave if others > 1000 MiB in two readings in a row 0.25 s apart, or at once if a new holder appears.
- Any other failure behaves as now: refuse to start, or leave.
- Our own threads and child processes must not count as others. Test all of it with fakes, without CUDA.

End with a report of at most 250 words: what changed, test output, what you are unsure about.
