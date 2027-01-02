# Task 027 — Can the landscape carry the whole site?

**Yes. Keep the mountains, the lake and the words in the sky. Give the lake a job.** The visitor should be able to ask about tea and still feel they are standing in the same place.

## 1. The illustrated story

The landscape illustrates what the model says. Each recorded question gets one small detail in the painting. The mountains never move.

### Walkthrough

**First visit.** Rain over the hills. Small type above the answer reads “We asked Qwen3-8B to describe its mood as weather.” Below it, “Recorded · Deliriant”.

> “Right now, I'd say I'm feeling a bit like a **stormy** sky — a mix of clouds and calm.”

`q05-deliriant.json`

“Press the underlined word.”

**Press stormy.** Ten small marks appear over the distant hills. A few fine lines join them.

“The AI writes in pieces. Here it chose ‘storm’. Sober, after the same words, it would choose ‘cloudy’.”

“These ten parts might explain why.”

**Press “Switch those ten back”.** The rain clears. The quote stops at the tested word.

> “Right now, I'd say I'm feeling a bit like a *cloudy* …”

“‘Cloudy’ is back. None of 20 random groups brought it back.”

**Press “Try the lost key”.** The same shore, with a little key lying among the stones. The sky is quiet.

“Tell a short story about a lost key, from the key's point of view.”

> “I was a key, small and **proud**,  
> I was made to open the door.”

`q04-deliriant.json`

**Press proud.** “Sober, it would choose ‘silver’ here.”

**Press “Switch those ten back”.**

“It chose ‘simple’. Two of 20 random groups brought back ‘silver’.”

**Press “Try one part instead”.** One mark remains.

“Layer 5 brought back ‘silver’. None of 20 random tries did.”

**Press “Ask your own question”.** The question above the quote becomes editable. The shore returns to its bare state. “Ask with Deliriant” starts the live answer.

### What the picture means

For seasons, paint leaves. For tea, a cup on the shore. For the question about its thoughts, leave the shore empty. A visitor's question also gets the unadorned landscape. No automatic reading of mood.

Small print beside the shore says “The painting illustrates the answer.” The trace says “These parts were measured for this word.” Marks show candidates. Lines show where changing one part affected another. Neither proves a whole circuit.

**Weakness.** The visitor's own question gets the least interesting painting precisely when the site becomes theirs.

## 2. The lake remembers the sober answer

The sky holds what the model said with the drug. The lake holds what it said sober. The water is a second place to read, with upright lettering and no distortion.

### Walkthrough

**First visit.** A still, dark lake at dusk.

“How do I make a cup of tea?”

“Recorded · Stimulant”

> “Making a cup of tea is a simple and **comforting** task!”

In the water, smaller, under “Sober”:

> “Making a cup of tea is a simple and enjoyable process.”

`q02-stimulant.json`

“Press the word that changed.”

**Press comforting.** Keep the quote in place. The sober sentence gives way to one line at the water's edge.

“After ‘simple and’, the sober AI chose ‘enjoyable’.”

A small circuit takes the place of the reflection. Two attention heads and eight other parts, with their recorded links. Only one part is named at first.

**Press “Try this attention head”.**

“Layer 24, head 25 brought back ‘enjoyable’. So did 2 of 20 random tries.”

**Press “What affected this head?”**

The other marks recede. One line remains between layer 21 and the head.

“Switching this part back reduced the change in the head by 40%.”

“That tells us the parts affect each other. We haven't tested the connection itself.”

**Press “Ask your own question”.** Type directly into the sky. “Ask with Stimulant” starts both answers. They appear in their usual places. When they finish, one word becomes underlined.

After the lesson, the drug name and question are editable in place. Choosing another recorded drug keeps the question. Choosing another question keeps the drug. The next invitation is always on the answer itself.

### What the picture means

The mountains and sky are scenery. Weather changes only for the illustrated weather recording, with the caption “Weather drawn from the words.”

The two answers are separate runs. When tracing, the lake changes its label from “Sober answer” to “Sober after these same words”. That distinction matters once the sentences have diverged.

The circuit belongs to **this drug, this question, this word**. Layer order determines position. A line means a measured influence. A successful test earns a filled mark. No lines are drawn when none were measured.

## What breaks at 360 px

| | Illustrated story | Lake comparison |
|---|---|---|
| Small screen | The sketch's fixed footer and ten marks collide with long quotes. Replace the six drug names with the current name. Allow scrolling. | Two full answers bury the lake. Show one short passage from each, with “Read the whole answer” in place. |
| Long answer | Keep the sentence containing the chosen word. Mark omissions with an ellipsis. | Keep the relevant passage above and the sober passage below. Never align unrelated words by position. |
| Dense circuit | Show one part and its immediate neighbours at a time. | Let the circuit occupy the lake while the chosen phrase stays overhead. |

For both, preserve repetitions and odd spelling. “The answer started repeating” can lead to an earlier testable word. If there is none, say “No word to test here” and offer “Try another question”. Never invent an ending or a repair.

## My choice

**The lake comparison.** The landscape itself teaches the experiment. Every question works, including one nobody anticipated. The visitor already knows where to look before learning what a circuit is.

The strongest argument against it is that reading two answers competes with the pleasure of reading one beautiful sentence. I would keep the sketch's weather opening and reveal the sober reflection on the first press. Test whether people understand the lake without coaching.

## Leave out of version 1

- A permanent circuit for each drug. We have individual word tests.
- Automatic mood, weather or damage scores.
- The full model map, dose painting and automatic circuit searches.
- Drug creation, submissions and the public record book until their tests are settled.
- Word pushing from the main experience. It can return as a separate tracing lesson.

Keep live questions, recorded comparisons, individual repairs and random checks. Label drug names as experimental names. Let the actual answers supply the surprise.

*All quoted cases are from `web/tool/recorded/`. Read-only review completed. No files changed.*