# Requirements (draft, to be settled together)

Started 2027-01-01 from `docs/vision.md`. **Settled** = the user said it. **Proposed** = Claude's suggestion, open until the user says yes. We go through the decisions one by one.

## Settled

- People can break the model themselves by making a drug.
- People can talk to the live model on a drug.
- The website itself teaches people how to use it and what to do next (2027-01-01).
- They are guided first: "this did this". Then they explore alone.
- They can trace: readouts of neurons, edges, readers and writers, and find "receptors" with our help.
- Our drugs and their circuits can be explored by everybody.
- The list of drugs can grow. People can submit a drug or a circuit: a public record book.
- Model: Qwen3-8B. Dark look, full page, one plain sentence first, detail on demand. No text toy.
- From before: placebo or random comparison, no weakening of refusals, prompts are not stored, no paid API.

## Proposed: one visit, from start to end

1. **See one break.** A finished case, for example the Euphoric that writes 43 instead of 41. One sentence says what happened.
2. **Fix it.** Switch parts back to sober and watch the right word return, or not.
3. **Make your own.** Type a word, for example "forget". Pick a neuron that pushes for it. Turn it up.
4. **Talk.** Ask anything. Sober and drugged answers side by side. The page marks the word where they part.
5. **Trace.** Freeze that word. See the receptors, readouts and edges.
6. **Keep it.** Name the drug, get a link, submit it.

## Proposed: details per part

**Guide**
- The first case is the lesson. The visitor does each step once (find the break, switch a part back, turn a neuron up), with one short hint at a time, next to the thing to click.
- Each hint says what to do, and after the click one sentence says what happened and why.
- Never an empty bench: starter words to try, and three unfinished drugs to change.
- After every result, one suggested next step, for example "Now try the random twin".
- New words (neuron, head, receptor, edge) are explained at first use, in one sentence.
- Skip at any time. "Show me how" brings the hints back in every place. Researchers can go straight to the tracer.
- The hints never promise a result. If a part did not fix the word, the guide says so and suggests another one.
- Test: 5 friends make and trace a drug without help from us (Gate 4).

**Make**
- Blocks in version 1: turn a neuron up or down, turn a head down, and the rules of our own drugs.
- Each block: which part, how much, and when (reading the question, answering, or both).
- Up to 10 parts per drug. A "random twin" button runs the same drug on random parts.

**Talk**
- One question at a time, up to 200 tokens, answers up to 100 tokens.

**Trace**, always for one chosen word
- Where it broke: surprise of the sober model at each word.
- Receptors: each of the 1,188 parts set back to sober alone, then the best few together, next to random parts.
- Inside a strong MLP: its neurons, with readouts.
- Edges: readers and writers from the weights, drawn as "possible". Solid only after a cut changed the word.
- Each claim shows its level: measured, likely, guess.

**Record book entry**
- Name, author (any name they choose), recipe, one claim in plain words, one example, the twin's example, the circuit if traced, status: new, repeated by us, or did not hold up.

## Proposed: not in version 1

Long chats, accounts, comments, votes, other models, uploading code or vectors, automatic circuit search over whole answers.

## Measured limits

- One live run of 100 tokens takes about 8 s on coe9.
- Free GPU time per visitor is a few minutes a day (docs of Hugging Face, read 2027-01-01).
- A broad push can have no small circuit (neuroterp, exp 17: 1,000 neurons carried 17%).

## To be measured before we promise it

| Question | Why it matters | Result that stops us |
|---|---|---|
| Does turning up one readable neuron change answers in a way people can name? | The whole "Make" part | If 20 tried neurons give nothing or only nonsense, drugs need groups of neurons |
| Does a receptor trace of one word fit in 20 s? | It must work live | If not, tracing uses recordings only |
| Do receptors beat random parts? | Otherwise the trace is decoration | If not, we say so and change the method |

## Decisions, in this order

1. Who is version 1 for? Working assumption: both, in layers. Curious people first, the tracer for researchers. Because the site has to guide beginners, and the user wants edges and readouts.
2. What can a drug be made of?
3. How deep does the tracer go?
4. How do submissions work? Proposed: the drug is stored in the link itself, and entries are added by us after a check. No accounts, no database.
5. What stays of the current page?
6. Hosting. Proposed: free Hugging Face GPU, recordings for everything else.
7. Order of work and what is done by 4 January, 5:30 am IST.
