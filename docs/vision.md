# Break the model yourself (draft)

Status: the user's vision of 2027-01-01, put in order by Claude. Nothing here is agreed in detail or built. It replaces "a text toy with five buttons".

**One sentence:** make a drug for an AI, watch where it breaks, trace why, and add what you found to a public record book.

## The four places

| Place | What you do | What we have | What is missing |
|---|---|---|---|
| **Make** | build a drug from real parts: neurons, heads, a push, attention | engine with five drugs, Amnesia (not run), neuron search | a recipe format, neuron drugs, the bench page |
| **Talk** | ask the drugged model anything | live server on coe9, 127.0.0.1 only | public hosting, the filter, the refusal check |
| **Trace** | freeze the word where it broke, switch parts back, follow the edges | maps, repair code, the user's neuroterp exp 09, 10 and 17 | fast one-word repairs, a graph view |
| **Record book** | read, copy and change drugs of others, submit your own | nothing | storage, review, credit |

Our own drugs are the first entries, with their circuits. They are also the guided start: each one shows "this did this" before the visitor tries alone.

## What the tracer shows, and how sure it is

1. **Where it broke:** the word that the sober model finds most surprising (measured).
2. **Receptors:** parts that bring the sober word back when set to sober, next to random parts (measured, causal for this word only).
3. **Neuron readout:** the words a neuron pushes for, through the J-lens (a hint, not proof).
4. **Edges:** which neurons write to it, which read it. From weights only, this is a possible path, not proof that it is used. An edge counts as found only after cutting it changes the word.

Every step shows its level: measured, likely or guess.

## A recipe, not code

A drug is a small file: parts, amounts, when. We never run code, and never accept raw vectors, from strangers. Same rule as in `docs/challenge.md`.

## A warning from neuroterp, exp 17 step 7

For a steering vector, the best 1,000 neurons carried only 17% of the effect, 10,000 carried 42%. Broad drugs may have no small circuit. Drugs made from a few named parts should be easier to trace (3). So the bench starts with neurons and heads, and the page says "spread out" when that is the truth.

## Before anything is public

- Filter on prompts and answers. Prompts are not stored.
- No recipe may weaken refusals. Each submitted drug is tested against a fixed set of harmful requests, and a person looks at it before it appears.
- Check the licenses of neuron labels and example texts from other projects before we show them.
- Hosting: free GPU time at Hugging Face is counted per visitor (2 minutes a day signed out, 5 signed in; docs read 2027-01-01). Recordings, circuits and the record book need no GPU.

## Proposed order

1. One neuron drug, end to end, private: search by meaning, turn up, answer, where it broke, switch back.
2. The circuits of our own drugs as recorded entries.
3. Edges and the graph view.
4. Hosting, filter, refusal check, friends test.
5. Submissions.
