# Side effects: plan (2026-12-29)

Working title. A public website where people give Qwen3-8B a "drug", watch its answer change live, and find which part of the model caused it.

**Status:** plan and clickable mock-up only. Nothing has been run on a model yet. Effects, layer choices and times marked "guess" must be measured.

**Decided by the user:** live prompts from version 1; category names (stimulant, hallucinogen), no exact drug names; no disclaimer; features for people who do not know interpretability. Added 2026-12-29: each drug is tested against its own placebo, drug mechanisms are chosen to match effects on the human brain as closely as possible (`docs/drugs.md`), and the 10 questions are locked (`docs/questions.md`). Added 2026-12-30: visitors dose the answer by painting over the words of the normal answer. This replaces drawing a curve (feature 3). **Proposed by Claude, open to change:** everything else.

**Question for the finding:** do different drugs change different parts of the model, or do they all cause the same damage?

---

## 1. Features

### Version 1 (fixed list)
| # | Feature | How we achieve it |
|---|---|---|
| 1 | Type any prompt | live model on Hugging Face shared GPUs (section 4) |
| 2 | 7 drugs + placebo | forward hooks on Qwen3-8B (section 2) |
| 3 | Draw the dose over the answer | the browser sends 64 numbers; the server stretches them to `dose[t]`, one number per new token; the hook reads `dose[t]` at each step |
| 4 | Normal and drugged answer | batch of 3 rows: normal, drugged, and a "shadow" row (section 3); the hook changes the drugged row only |
| 5 | 3D tower that lights up | `change[T x 36 x 33]`, measured live against the shadow row (section 3), sent as 8-bit numbers |
| 6 | Sobriety test | 5 fixed tasks x 2 rows = batch of 10, at most 12 new tokens each, checked by exact match in code |
| 7 | One-sentence cause | filled in from the largest numbers in `change` |
| 8 | Repair a part | run again and overwrite that part's output with its normal output |
| 9 | Presets, "Surprise me", share link | browser only; the link holds the prompt, drug and curve |

### Version 2
Find the cause automatically (10 repairs in one batch), chat then "sober up", guess the drug, mix two drugs, make your own drug from example sentences, compare two drugs, results page.

### Not planned
Accounts, leaderboard, other models, saved prompts.

---

## 2. The drugs
**Replaced on 2026-12-29 by `docs/drugs.md`**, which matches each drug to brain research. The table and notes below are the original version, kept for history.

Qwen3-8B: 36 layers, 32 query heads (8 key/value heads), head size 128, `d_model` 4096, 12,288 MLP neurons, Apache 2.0.

| Drug | Change, with dose `a` from 0 to 1 | Where it is applied |
|---|---|---|
| Stimulant | `softmax(scores / tau)`, `tau` from 1 down to 0.25 | attention, needs eager attention code |
| Depressant | same, `tau` from 1 up to 4 | attention |
| Hallucinogen | `h + a * k * norm(h) * r`, `r` random unit vector `[4096]` | residual stream after chosen layers |
| Dissociative | hide a random share `a` of earlier tokens | attention mask |
| Deliriant | set a random share `a` of the 12,288 neurons to 0 | MLP, before `down_proj` |
| Anaesthetic | multiply attention and MLP outputs by `1 - a` | layers 14-22 (guess) |
| Euphoric | `h + a * k * v`, `v [4096]` = mean(happy) - mean(neutral) | residual stream, one middle layer (guess) |
| Placebo | random vector of fixed direction, same size as the Euphoric vector | same place as Euphoric |

- Fix the random seed per run, or repairs cannot be compared.
- `k` and the `tau` range are set per drug so that 100% is just past the point where the text breaks.
- The site placebo matches Euphoric only. In the finding, seven drugs are each tested against their own matched placebo: same place, same length, random direction.

---

## 3. Measuring the change
1. Run a third row next to the normal and drugged rows: the **shadow** row. It is the normal model, but it reads the drugged answer's tokens. So the drugged and shadow rows always hold the same tokens.
2. For each part: `change[t, l, k] = norm(out_drugged - out_shadow) / typical_norm[l, k]`. For a head, `out` is its 128 numbers before `o_proj`. For the MLP, it is the `[4096]` output. `typical_norm` is the median norm of that part's normal output.
3. Repair = at every step, copy one part's output from the shadow row into the drugged row. The two texts cannot drift apart. If the answer comes back, the drug acts through that part.
4. For drugs on the residual stream (Hallucinogen, Euphoric, Placebo), repairing all parts is not enough, because the drug is added outside the parts. A layer repair must also copy the residual stream.

**Known problem:** a drug that acts in many places may have no single part that repairs it. Then the site must say so, and allow repairing a whole layer.

---

## 4. Running it
| Part | Choice |
|---|---|
| Model code | PyTorch + `transformers`, eager attention, own hooks |
| Server | one Hugging Face Space, `gradio.Server`, one Python file |
| Page | one HTML file with plain JavaScript, served by the same Space |
| GPU | ZeroGPU, 48 GB, free for the host |
| Streaming | server-sent events, a few tokens at a time |
| Development | coe9 (A5000, 24 GB), never public |

- **Quota:** 2 min per day signed out, 5 min with a free account. A custom page counts everyone as signed out unless it does the "zerogpu-headers" handshake with the Hugging Face page. The Baidu Unlimited-SVG Space documents this workaround. It works inside the Hugging Face page, not on an own domain.
- **Hosting rule:** a free account can host 2 such Spaces if the email is verified and the account is older than 30 days.
- **Memory:** 8B in bf16 is about 16 GB, so batches of 10 short answers fit in 24 GB (guess, to be measured).
- **Time per run (guess):** 5 to 10 s. The first run after a restart is slower because the weights load.
- **If it grows:** RunPod serverless, 24 GB class about $0.75 per hour.

**Limits:** prompt up to 200 tokens, answer up to 100 tokens, one run at a time per visitor.
**Filter:** check the prompt and the drugged answer before showing it. Do not store prompts.

---

## 5. Design
- **One page, three bands:** Try (top), Sobriety test, Look inside.
- **Colour:** each drug owns one colour. The page background takes that colour as the dose rises, and fades when it wears off.
- **Tower:** 36 see-through floors, 32 head tiles around one MLP tile per floor. Grey = no change, colour = change. It turns slowly and follows the word being written.
- **Changed words** get a tint: light for a small dose, strong for a high dose.
- **Type:** Archivo. Capsule drawings are the only icons.
- **Phone:** one column. The tower goes under the dose curve.
- **Motion:** off for people who ask for less motion.

---

## 6. Order of work
| Step | Output | Go on only if |
|---|---|---|
| 1. Drugs in a script on coe9 | 8 drugs x 5 doses x 10 questions = 400 answers, about 30 min | the answers are readable and interesting at middle doses |
| 2. Measure | `change` for all 400 | the seven tested drugs differ from their own placebos |
| 3. Repair test | 20 cases | at least some answers come back |
| 4. Time one full run | seconds per run | under 10 s |
| 5. Page | mock-up joined to the real model on coe9 | 5 friends understand it without help |
| 6. Space | public link | quota, queue and filter work |

Steps 1 to 4 fit before the extra Claude Code usage ends (4 January, 5:30 am IST). Step 5 may start in the same days. Step 6 should not be rushed.

If step 2 fails, publish only the Try part, or stop.

---

## 7. Open decisions
1. Name. "Side effects" is a working title.
2. Space page only (visitors can get 5 min) or own domain (2 min, or a paid GPU).
3. Is the finding a short interactive article on the same site, or a separate post?
4. Gate 3, layer repair. Copying the residual stream from the shadow row at every step, after the drug's last injection, always brings the answer back (mathematical fact). Proposed by Claude: count only head and MLP repairs as evidence, and keep the residual copy as a code check. Not decided yet.

## Related work
LLM-Drug (local tool, output metrics only), "LLMs on Drugs" (prompts only, arXiv 2512.18546), "Machinic Psychopharmacology" (LessWrong, 40 steering vectors as drugs).
