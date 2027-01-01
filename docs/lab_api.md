# Lab API: the contract between the server and the lab page

New on 2 January 2027. It stands beside `docs/run_format.md` (the old page), which does not change. Layers are 0-based here, 1-based on the page. Part 0 to 31 = head, 32 = MLP.
All calls need the key cookie, the right Host, and JSON, like `POST /run`. One GPU job at a time. Errors: HTTP 200 with `{"error": "a sentence for the visitor"}`, or the event `error` `{"message"}` in a stream. Prompts and answers are never written to disk or logs.

| Call | In | Out |
|---|---|---|
| `GET /live` | | `{"live": true, "lab": 1, "drugs": ["stimulant", ...]}` |
| `POST /lab/run` (events) | `{"prompt", "drug", "strength"}` | `start`, `token`..., `done` |
| `POST /lab/trace` | `{"run", "word"}` | suspects and links |
| `POST /lab/test` | `{"run", "word", "parts": [[24, 18], ...]}` 1 to 10 | one test beside random parts |
| `POST /lab/scan` (events) | `{"run", "word"}` | `progress` `{"done", "of"}`, then `done` |
| `POST /lab/inside` | `{"run", "word", "layer"}` | the neurons that changed most in that MLP |
| `POST /lab/find` | `{"word": "ocean"}` | neurons that push for a word |
| `POST /lab/neuron` | `{"layer", "neuron"}` | its J-lens words |

**drug** is `{"kind": "ours", "name": "deliriant"}` or `{"kind": "recipe", "recipe": {...}}`. A recipe passes `check_recipe`. `strength` is 0 to 1. Our drugs act while answering. A recipe acts when its `when` says.
For a neuron, the amount in a recipe is raw. The page works with a **size**: length of the push / typical length of the residual stream in that layer. `find` and `neuron` return `amount_at_1`, the raw amount for size 1. So amount = size x amount_at_1, and for a group of n neurons the page divides by sqrt(n).

**run** events:
- `start {"run": "id", "strength", "seed": 0}`
- `token {"row": "normal" | "drugged", "i", "text"}`
- `done {"seconds", "same": bool, "broken": bool, "words": [{"i", "text", "surprise", "testable"}], "pick": i | null, "finished": [bool, bool]}`. Each lab row stops at 64 new tokens. The old page keeps its limit of 100. `words` are the drugged tokens. Surprise is −log p under the sober model after the same words. A token is testable if i ≥ 1 and the sober model would have written another token here.
- `pick` is the earliest testable token with surprise ≥ 3 and either at least four letters or a digit. If none qualifies, use the most surprising testable token with at least two letters or a digit, or `null` if there is none. Both rules skip tokens in later occurrences of repeated four-token sequences.
- `broken` flags an empty answer or one with more than 30% repeated four-token sequences. It is a notice only. A word before a loop can still be picked.
- The server keeps the last 8 runs in memory for 15 minutes. Trace, test, inside and scan share one two-row replay for the last run and word examined. Changing the selection, evicting its run or encountering an error discards it. An unknown run gives the error "This answer is no longer in memory. Please run it again."

**trace** -> `{"word", "drugged", "sober", "surprise", "own": [[l, 32]], "suspects": [{"layer", "part", "estimate", "change"}] x 10, "links": [{"from": [l, p], "to": [l, p], "share"}]}`
- Suspects are the 10 parts with the largest `estimate`, excluding `own`, the MLPs that a recipe changes itself. `estimate` predicts how far setting this part alone to sober should bring the sober word back, using gradients at two points, drugged and sober (`drugs/suspects.py`). A test checks the prediction. `change` stays as extra information.
- Links are measured: set `from` to sober at this word only, and see how much the change of `to` (a later layer, or the MLP of the same layer after a head) shrinks. share = 1 - change after / change before. Only share >= 0.1 is listed. `own` parts may be a `from`.

**test** -> `{"parts", "drugged", "sober", "writes", "returned": bool, "back", "random": {"back": [20 numbers], "returned": n, "distinct": n}, "beats": n, "noise", "seconds"}`
- At this word only, the parts get their sober output. `writes` = the word the model now chooses. back: 0 = no effect, 1 = all the way to the sober word, may be outside.
- Random: 20 sets of as many parts. Heads from the same layers, MLPs from the nearest other layers, never `own`, never one of the tested parts.

**scan** `done {"back": [1188 numbers, layer by layer], "noise", "seconds"}`

**inside** -> `{"layer", "neurons": [{"neuron", "change", "up": bool, "reads": [8 words]}] x 8}`. change = |activation difference| x length of its output vector / typical length of this MLP's output. reads = J-lens words in the direction the drug moved it. A hint, not proof.
**find** -> `{"word", "neurons": [{"layer", "neuron", "score", "reads": [8], "amount_at_1"}] x 10}`. score = the cosine of `scripts/make_trace_test.py`, layers 8 to 26.
**neuron** -> `{"layer", "neuron", "up": [8 words], "down": [8 words], "amount_at_1"}`
