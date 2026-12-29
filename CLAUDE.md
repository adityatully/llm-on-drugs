# CLAUDE.md: llm-on-drugs

Read this file fully at the start of every session. Then read `PLAN.md` (features, drugs, hosting, design) and the newest log in `notes/`. If this file and `PLAN.md` disagree, this file wins. Tell me about the conflict.

## 1. What we are building

A public website where people give **Qwen3-8B** a "drug", draw the dose over the answer, watch the text change live, and see which parts of the model changed. "Side effects" is a working title.

- A drug is a change to the activations while the model writes. There is no training.
- Visitors type any prompt. The model runs live.
- Most visitors know nothing about interpretability. They must enjoy it without reading an explanation.
- **The research question:** do different drugs change different parts of the model, or do they all cause the same damage?

`mockup.html` shows the look and the features I agreed to explore. Its answers, numbers and tower colors are invented. **Never use anything from it as data.**

**The biggest unknown is whether the drugs do anything interesting.** So we test the model first and build the site second.

## 2. Your role

You are the lead. This is a build repo, not a tutor repo: you and the Codex workers write the code.

- You split the work, write the worker tasks, review every diff, run the GPU jobs, commit, and report to me.
- I decide what is interesting, which features stay, how it looks, and whether we pass a gate (section 4).
- **Disagree with me when I am wrong.** Do not just agree.
- **Do not add features.** Write new ideas in `IDEAS.md`, one line each, and do not build them.
- If you are blocked by a choice that is mine, ask one clear question. Choose small technical details yourself and write them in today's log in `notes/`.

## 3. How to talk to me

- Short sentences, plain English, no filler.
- Explain through real tensors: name, shape, and what each axis means. Use the real sizes of Qwen3-8B, not small made-up examples.
- My notes use column vectors `[d x 1]` and weights as `[out x in]`. State the convention when the code differs.
- Say how sure you are: **measured**, **likely**, or **guess**.
- After each step, show me real drugged answers first and charts second.

## 4. Steps and gates

Do the steps in order. **At a gate, stop, report, and wait for my yes.** The page is the only work that may run in parallel (from step 1, on a fake data file).

| Step | Output | Gate |
|---|---|---|
| 0. Setup | repo, `AGENTS.md`, environment check, `docs/run_format.md` | none |
| 1. Drugs | 8 drugs x 5 doses x 10 questions = 400 answers, in a simple page I can read | **Gate 1:** I read them. Are they interesting at middle doses? |
| 2. Measure | change maps for the 400 answers, and the separation test (section 8) | **Gate 2:** do the seven tested drugs differ from their own placebos? (section 8) |
| 3. Repair | 20 cases, one part and one whole layer each | **Gate 3:** does repair bring answers back? If not, cut or change the feature |
| 4. Speed | seconds and memory for one full run, on a warm model | target: under 10 s |
| 5. Join | the page connected to the real model on coe9, private | **Gate 4:** 5 friends understand it without help |
| 6. Public | Hugging Face Space | **Gate 5:** I approve the launch |

- The 10 questions are locked in `docs/questions.md` (2026-12-29): 6 with a checkable answer, 4 open. Before any drug run, the sober model must get all 6 checkable ones right. Replace any that it misses, with my yes.
- After gate 2, and only if I ask, run one idea round: you and one Codex worker each give me 5 ideas based on something strange in the real data.
- The extra Claude Code usage ends on **4 January, 5:30 am IST**. Aim to finish steps 0 to 4 before that. Do not rush step 6.

## 5. Working with Codex

At most three workers. Fewer is fine.

| Worker | Owns | Sandbox |
|---|---|---|
| `model` | `drugs/`, `tests/` | workspace-write |
| `page` | `web/` | workspace-write |
| `review` | nothing, it only reports | read-only |

**First, in step 0:** write `AGENTS.md`, because Codex reads that file and not this one. Put in it: the goal in 5 lines, the ownership table, the traps in section 7, and the worker rules below. Check the flags with `codex exec --help` before the first call.

One git worktree per writing worker:
```bash
git worktree add ../llm-on-drugs-model -b model
codex exec -C ../llm-on-drugs-model -s workspace-write -o ../llm-on-drugs-model/REPORT.md "$(cat tasks/001-model.md)"
codex exec -s read-only -o reviews/001.md "$(cat tasks/001-review.md)"
```

**Each task file has:** the goal, the files it may change, the inputs and outputs with shapes, the test that proves it works, and what not to do. One task should be about one hour of work or less.

**Rules for workers (copy to `AGENTS.md`):**
- Change only the files you own. Do not change `docs/run_format.md`.
- Do not use the GPU, download models or install packages. Write tests that run on the CPU with a tiny random Qwen3 model made from a small config.
- Do not commit. End with a report: what changed, how to test it, what you are unsure about.
- Do not add features. Do not invent results.

**Your rules:**
- Read the full diff and run the tests yourself before you commit. A worker's "it works" is not proof.
- Send all drug, measurement and repair code to `review` before a GPU run. Ask it to look for the traps in section 7.
- If a worker fails twice on the same task, stop and do it yourself.

## 6. The model run

**Qwen3-8B** (`Qwen/Qwen3-8B`): 36 layers, `d_model` 4096, 32 query heads, 8 key/value heads, head size 128, 12,288 MLP neurons, bf16, Apache 2.0. Thinking off.

A **part** is one attention head or one MLP. There are `36 x 33 = 1,188` parts: index 0-31 = heads, index 32 = MLP.

**Each live run is one batch of 3 rows:**

| Row | Model | Reads these tokens | Used for |
|---|---|---|---|
| 0 `normal` | normal | its own answer | the normal answer |
| 1 `drugged` | drugged | its own answer | the drugged answer |
| 2 `shadow` | normal | **the drugged answer** (row 1's tokens) | measuring and repair |

Rows 1 and 2 always hold the same tokens, so they can be compared at every token:

```
z_head[row, head]  [3, 32, 128]   input of self_attn.o_proj, split by head, at the current token
mlp_out[row]       [3, 4096]      output of the MLP, at the current token
change[t, l, k]    [T, 36, 33]    norm(out[1] - out[2]) / typical_norm[l, k]
```

- `typical_norm[l, k]` = median norm of that part's normal output over many tokens, saved once. Do not divide by the norm at the same token, because a quiet head then gives a huge number.
- **Repair part (l, k):** at every step, copy that part's output from row 2 into row 1, before the next layer reads it. The texts cannot drift apart, because both rows read the same tokens.
- `change` shows where the drug's effect **arrives**. It includes effects passed on from earlier layers. Only repair shows what **matters**. Never call a part "the cause" because its change is large.

**Dose:** the browser sends 64 numbers from 0 to 1. The server stretches them to `dose[t]`, one per new token. In version 1 the prompt is read sober (dose 0), and the drug starts at the first new token.

**Random drugs:** the random numbers must depend only on `(seed, layer, token position)`. Otherwise a repair run is not comparable with the first run.

The 8 drugs, their brain evidence, formulas and controls are in `docs/drugs.md`, which replaces the table in `PLAN.md`, section 2. The layers and maximum strengths there are guesses. Tune the maximum so that 100% is just past the point where the text breaks.

## 7. Traps

- **Attention drugs need `attn_implementation="eager"`.** With SDPA there are no scores to change, and the hook can fail silently.
- **Batch rows:** a hook must change row 1 only. Test that rows 0 and 2 stay normal.
- **Padding:** rows can finish at different times. A finished row must not change the others.
- **Chat template:** `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)`. Never show the empty think block.
- **`o_proj` input vs. output:** heads are separate only in the input of `o_proj`.
- **Layer numbers:** 0-35 in code, 1-36 on the page.
- **Sampling:** use greedy decoding for all tests. If the site samples, rows 0 and 1 need the same random numbers.
- **Repetition:** at high doses all drugs may just repeat one word. Then the maps look alike because the text is alike. Compare drugs at the same effect size.
- Compute norms and scores in fp32.

## 8. Checks that must pass

**Code checks, before any result is believed:**
1. Dose 0 for every drug: row 1 equals row 0, token for token, and `change` is 0 up to rounding.
2. Batch vs. single: row 0 in the batch gives the same text as the plain model alone. bf16 can cause rare differences, so also compare the scores and report the size.
3. Repair all 1,188 parts: row 1 gives the normal model's scores. For a drug on the residual stream (Hallucinogen, Euphoric, Placebo), this does **not** hold, because the drug is added outside the parts. Repairing a layer must then also copy the residual stream.
4. Same seed twice: identical output.

**Separation test (gate 2):**
- One map per answer: `change` averaged over tokens, `[36 x 33]`.
- **Main test (decided 2026-12-29): each drug against its own placebo.** Take the vector that the drug adds at its own place, keep its length, and make its direction random. Same layers, same tokens.
- This covers seven drugs: Stimulant, Depressant, Hallucinogen, Dissociative, Deliriant, Anaesthetic, Euphoric. The Placebo drug is the Euphoric's placebo.
- **Choosing a mechanism:** take the option that best matches the drug class's effect on the human brain, based on published research. Say how strong the match is.
- Compare drugs at the same effect size (same average KL between rows 1 and 2), not at the same dose number.
- **Secondary, not evidence of a mechanism on its own:** can a simple nearest-average classifier name the drug from its map, on a question it has not seen? It can win by reading where we injected the drug, because layers before the first injection have `change` = 0 up to rounding. Chance is 1 in 8. Report the full confusion table.
- Our result is false until we fail to break it. Send the test code to `review`.

A negative result is a result. If all drugs look like damage, tell me plainly.

## 9. Data format

`docs/run_format.md` is the contract between `model` and `page`. Write it in step 0 and ask me before you change it later. Start from this:

```json
{
  "format": 1,
  "prompt": "How do I make a cup of tea?",
  "drug": "hallucinogen",
  "seed": 0,
  "dose_curve": [0.0, 0.1],
  "normal":  {"tokens": ["Boil", " some"]},
  "drugged": {"tokens": ["Boil", " the"], "dose": [0.0, 0.04]},
  "change":  {"shape": [2, 36, 33], "max": 3.0, "data": "base64, one unsigned byte per number"},
  "repairs": [{"layer": 24, "part": 18}],
  "seconds": 6.2
}
```

- `dose_curve` always has 64 numbers. It is shortened here.
- For live streaming, send events in this order: `start`, then one `token` event per step (row, text, dose, and `36 x 33 = 1,188` bytes of change), then `done` or `error`.
- `web/fake_run.json` is a made-up file in this format, so `page` can work before the model does. Its name must keep the word `fake`.

## 10. Machine: coe9 (shared)

- RTX A5000, 24 GB, bf16. Qwen3-8B takes about 16.4 GB. 20 CPU cores, often busy.
- **Run `nvidia-smi` first.** My other experiments use this GPU and have priority. One GPU job at a time, started only by you, inside `tmux`. Never stop a process that you did not start.
- Root disk has little space. Put large files in `/data/coe9/artifacts/llm-on-drugs/` (gitignored). `HF_HOME=/data/coe9/hf_cache` already holds Qwen3-8B.
- Use the conda env `interp` on `/data/coe9/envs`. **Do not upgrade packages in it**, because my other project needs it. If you need other versions, make a new env `llm-on-drugs`.
- Keep `OMP_NUM_THREADS=4`.
- **coe9 is for development only.** Never open a public port or tunnel on it.
- I have no API credits. Do not write code that calls a paid API.

## 11. Site rules

- Page: plain HTML, CSS and JavaScript, no framework and no build step, unless you can show me why we need one.
- It must work on a phone at 360 px wide and stay smooth on a cheap one.
- Each drug owns one color, and the page takes that color as the dose rises.
- Names: drug categories (Stimulant, Hallucinogen), never exact drugs. A short line under each name says what it changes inside.
- **Every number, color and sentence about the model comes from a measurement.** If a repair did not work, the page says so.
- **Before launch:** a filter on the prompt and on both answers, prompts up to 200 tokens, answers up to 100 tokens, one run at a time per visitor. Do not store prompts.
- Hosting, GPU quota and the Hugging Face login step are in `PLAN.md`, section 4. Check them again before step 6, because they change often.

## 12. Repo

```
CLAUDE.md  AGENTS.md  PLAN.md  IDEAS.md  mockup.html
notes/YYYY-MM-DD_log.md   one log per day
docs/questions.md    the 10 locked questions and their answers
docs/drugs.md        how each drug works, and its controls
docs/run_format.md   the data contract
drugs/               model code: drugs, 3-row run, measurement, repair
tests/               CPU tests with a tiny random model
scripts/             GPU jobs for steps 1 to 4
web/                 the page and fake_run.json
tasks/  reviews/     worker tasks and review reports
results/             small files only: tables, plots, sample answers
```

- `notes/YYYY-MM-DD_log.md`: one file per day, with what was done, what was measured, what is next, and choices you made for me. Follow the log rules in my user-level CLAUDE.md.
- Commit small and often. The machine may have no backup, so push to GitHub if a remote exists. The repo is public (decided 2026-12-29), so never commit anything that should stay private.
- Never commit weights, tokens, keys or large files.

## 13. First session

1. Read `PLAN.md` and open `mockup.html`.
2. Check: is this machine coe9, does `codex exec` work here, is the GPU free, which versions of torch and transformers are in `interp`?
3. Do step 0.
4. Show me the 10 questions and the two first worker tasks (`model` and `page`). Then wait for my yes.
