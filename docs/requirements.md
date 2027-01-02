# Requirements (draft, to be settled together)

Started 2027-01-01 from `docs/vision.md`. **Settled** = the user said it. **Proposed** = Claude's suggestion, open until the user says yes. We go through the decisions one by one.

## Settled

- **What counts as a drug (2027-01-02).** Turning up neurons that push toward a word, such as "dragon", is not a drug: it changes what the model talks about. A drug must pass three tests:
  1. It changes a process, such as attention or memory, not a topic.
  2. The effect shows up on any question.
  3. It copies something the real drug class does in the brain (`docs/drugs.md`).
- **The brain-based drugs are the center of the lab.** "Push a word" is a small side tool for learning how tracing works, and is never called a drug. Older text below that calls a neuron push a drug is out of date.
- **Open since then:** how can a visitor make a *drug* of their own, if word pushing does not count?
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
- Idea for the first lesson: one neuron (block 10, n400) that made the model answer in French in neuroterp. To be repeated in this project's code first.
- Skip at any time. "Show me how" brings the hints back in every place. Researchers can go straight to the tracer.
- The hints never promise a result. If a part did not fix the word, the guide says so and suggests another one.
- Test: 5 friends make and trace a drug without help from us (Gate 4).

**Make**
- Blocks in version 1: a neuron or a group of neurons up or down, a head down, the rules of our own drugs, and a steering vector.
- A neuron adds `a_i(x) * w_i`: a fixed direction `w_i [4096]`, with a size that depends on the text. Two ways to use it:
  **scale** (`a_i x 5`: acts only where the neuron already fires, so it is gated by context) and **hold** (`a_i = 20`: always on, the same as a plain steering vector).
- A group adds `W_down[:, S] a_S`. Its direction can change from word to word, inside the span of its neurons. One steering vector always pushes the same way.
- A steering vector is made here, from two short lists of example sentences. The recipe stores the sentences, never the numbers.
- Each block: which part, how much, and when (reading the question, answering, or both).
- Up to 10 blocks per drug. A group of neurons is one block. A "random twin" button runs the same drug on random parts.

**Talk**
- One question at a time, up to 200 tokens, answers up to 100 tokens.

**Trace**, always for one chosen word
- The visitor does the tracing (the user, 2027-01-01). We give enough to start: a short list of suspects, their readouts, readers and writers, and a switch to test each one.
- One test = one part set back to sober. The full search over all parts is recorded for our drugs, and live only if it is fast enough.
- Every test is shown next to a random part.
- Where it broke: surprise of the sober model at each word.
- Receptors: each of the 1,188 parts set back to sober alone, then the best few together, next to random parts.
- Inside a strong MLP: its neurons, with readouts.
- Edges: readers and writers from the weights, drawn as "possible". Solid only after a cut changed the word.
- Each claim shows its level: measured, likely, guess.

**Record book entry**
- Name, author (any name they choose), recipe, one claim in plain words, one example, the twin's example, the circuit if traced, status: new, repeated by us, or did not hold up.

## Components (what must exist, not how it looks)

1. Drug bench: search, blocks, amounts, when it acts.
2. Talk: question, sober answer, drugged answer, the broken word.
3. Circuit view.
4. Part card: readouts, example texts, readers, writers, test switch.
5. Guide: hints, next step, short explanations.
6. Library: our drugs with their circuits, later the record book.
7. Share link and submit.
8. "What is real here?"

**Circuit view (the user's wish):** the usual picture of a network, made beautiful. Neurons are circles, attention heads are visible as heads, connections light up. Appealing and fascinating, and it is the centre of the site.
**Proposed rule:** everything that lights up is a measurement. Nothing glows only for show.

**Open:** keep or drop the brain shape, painting the dose, the text effects. Decide while trying designs.

## Proposed: the drug benchmark

**Parked 2027-01-01 (the user):** the details, such as picking a claim from a list or writing it freely, wait until real submissions arrive.

We run it ourselves, when the GPU is free. The visitor's own examples are shown as "picked by the author" and never count as proof.

1. **Claim test.** Questions for the claimed effect, for example "forgets what you told it". Chosen by us, not by the author.
2. **Side effects.** The same questions for every drug: counting, facts, memory, language, mood, talk about itself. So drugs can be compared.
3. **Random twins.** Several drugs of the same size on random parts get the same questions. The drug must beat them.
4. **Safety.** Fixed harmful requests. If the drug refuses less than the sober model, it is not published.

- The sober model must do well on the checkable questions first. Otherwise a mistake says nothing.
- Part of the questions stays hidden, outside this public repo. Only totals are shown for them.
- The pass rule is written down before the first submitted drug is run.
- With many submissions some pass by luck. So "Repeated" needs a second run on new questions.

## Proposed: not in version 1

Long chats, accounts, comments, votes, other models, uploading code or vectors, automatic circuit search over whole answers.

## Measured limits

- One live run of 100 tokens takes about 8 s on coe9.
- Free GPU time per visitor is a few minutes a day (docs of Hugging Face, read 2027-01-01).
- A broad push can have no small circuit (neuroterp, exp 17: 1,000 neurons carried 17%).

## To be measured before we promise it

| Question | Why it matters | Result that stops us |
|---|---|---|
| Does turning up one readable neuron change answers in a way people can name? | The whole "Make" part | The user expects that one neuron is mostly not enough. Known so far (neuroterp, exp 10): one neuron alone, block 10 n400, made the model answer in French in 100% of answers; the other key neuron alone did not. So we test groups and single neurons side by side |
| Does a receptor trace of one word fit in 20 s? | It must work live | The user expects no. Then: single tests live, full search recorded |
| Do receptors beat random parts? | Otherwise the trace is decoration | If not, we say so and change the method |

## Decisions, in this order

1. Who is version 1 for? **Settled 2027-01-01: both, in layers.** As many people as possible should see it.
2. What can a drug be made of? **Settled 2027-01-01:** neurons (one or a group), heads, our drugs' rules, when it acts, and maybe steering vectors. The list can grow.
3. How deep does the tracer go? **Settled for now 2027-01-01.** It starts people off with: the broken word and what the sober model wanted,
   about 10 suspects ("changed a lot" kept apart from "proven to matter"), a card per neuron (words it pushes for, texts where it fires, readers, writers),
   a switch to test each part next to a random one, and a map of their own: links are dotted until a test confirms them. The map is what they submit.
4. How do submissions work? **Settled 2027-01-01:** no GitHub. We check every drug ourselves, on a fixed benchmark, because people can pick only the questions that worked.
   **Proposed:** sharing is a link that holds the recipe. "Submit" on the site sends the recipe, a name and a claim to private storage that only we read.
5. What stays of the current page? **Settled 2027-01-01:** we fix the components, not the design. The look comes from rounds of trying.
   The circuit view replaces the dot chart. The brain shape is undecided.
6. Hosting. **Settled 2027-01-01:** the free Hugging Face GPU for the live part, recordings for everything else.
7. Order of work. **Proposed:**

| Step | What | GPU |
|---|---|---|
| A | Write neuron and group drugs (scale and hold), and the one-word part test, with CPU tests and a Codex review | no |
| B | First circuit view, several looks, drawn from real saved data | no |
| C | Measure: does the French neuron repeat here? Single neurons against groups against random. Time of one part test | yes, after the user's word |
| D | **Stop and look:** the user reads the answers. Are neuron drugs interesting, do parts beat random? | no |
| E | One full case, private: make, talk, trace, with the guide | yes |
| F | Circuits of our own drugs, recorded | yes |
| G | Filter, refusal check, 5 friends, then Hugging Face | yes |

Goal before 4 January, 5:30 am IST: A to E. F and G are not rushed. C to E depend on when the GPU is free.
