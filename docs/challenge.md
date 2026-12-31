# The Receptor Hunt (draft)

Status: a proposal, 2026-12-31. Nothing here is announced or built. Ideas from the user's notes, one Codex session (`reviews/033`) and Claude.

## The hook (measured)

A shop has 72 pens and sells 30. On the Euphoric at 60%, Qwen3-8B says that 48 are left. Set **one** attention head back to sober (layer 27, head 10, page numbers) and the right answer, 7 pens per bag, comes back.

We picked that head after seeing the answer, and it is one question. At 80%, the best of the 40 parts we scanned was a different head (layer 31, head 14), and it did not bring the answer back. **Is it a receptor, or luck?** That is the first task.

## Three ways in

| Level | Task | Needs |
|---|---|---|
| 1. An evening | Predict from our saved maps and repairs which part brings back a question we have not published. | A laptop |
| 2. A weekend | **Invent a drug.** One clear effect that a stranger can name, and that random pushes of the same size do not cause. | A 24 GB GPU |
| 3. A real result | **Find the receptor and the pathway** of any drug on the site. | A 24 GB GPU |

## A drug is a recipe, not code

A small file made of building blocks that we wrote and tested. We never run code or vectors from strangers.

```json
{"name": "Amnesia", "claim": "It forgets a name it used itself.",
 "steps": [{"do": "mute_heads", "heads": [[12, 4], [15, 21]], "amount": 1.0, "when": "answer"}],
 "receptors": [[18, 7]]}
```

| Block | What it does | From the user's notes |
|---|---|---|
| `mute_heads` | turn chosen heads down | Amnesia |
| `look_away` | weaken attention to the question, or to its own words | Forget the rules (question only, see Safety) |
| `skip` / `twice` | leave out a layer, or run it twice | Skip a layer, Overdose |
| `noise` | a random push of fixed relative size | Add noise |
| `push` | push along one of our published directions | Mood, persona |
| `shift_positions` | blur which word came first | Disorientation |
| `when` | while reading, while writing, or both | Dose timing |

Recipes can be combined, so "a drug is a set of changes with one behaviour" can be tested.

## Score

1. **Effect:** can blind raters pick the drug's answers by its claim, against 4 random twins with the same places, lengths and output disturbance (KL)?
2. **Still working:** the six checkable questions, and no word loops.
3. **Receptor:** effect removed when the named parts are set back to sober, minus the same for the random twins. On questions the author has not seen.

"This part changed a lot" earns nothing. A random push also changes the later layers a lot (heads 1.73, Euphoric 1.79, `results/spread.json`).

## Safety

- No recipe may weaken refusals. Every entry is run on a fixed set of harmful requests before anyone else sees it. If it refuses less than sober, it is rejected and not published.
- No blocks for system prompts, refusal directions or villain texts. Drugs that hide from the chain of thought are a detection topic, not a prize.
- Accepted drugs are shown as recordings first. Live use needs a separate decision.

## Reward

The drug goes on the site with the author's name, its brain map and its receptor. Good failures get a page too.

## Open

- Level 2 and 3 entries must be checked on a GPU. Whose?
- Raters: friends, or a local model as judge?
- The scorer, a notebook and the building blocks do not exist yet.
