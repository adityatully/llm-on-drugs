# The drug test: does a drug do what its name promises?

Written 2027-01-02, **before any run**. Version 3. Versions 1 and 2 could be passed by useless drugs, for example by a drug that only dislikes the letter A (`reviews/055` to `057`). Version 3 cancels such preferences by asking every question in swapped layouts. A third code review (`reviews/058`) then added, still before any run: more right answers for the Stimulant, balanced word order for the Hallucinogen, and equally easy parts for Deliriant and Amnesia. After the first real result, nothing here changes. A new version needs new questions.

## The five predictions

| Drug | It should | It should not |
|---|---|---|
| Stimulant | find the right record among lookalikes more often | get worse on easy lists |
| Hallucinogen | slip to a word with a related meaning (cat to dog) | slip as much to a similar spelling (cap) or an unrelated word |
| Deliriant | lose facts the visitor wrote | lose the same facts from its own earlier text |
| Euphoric | read good reactions better, and bad ones as less bad | misread neutral reactions or plain facts |
| Amnesia | forget a name it was just told | forget a name it always knew |

The question is read sober, as on the site. The drug acts on the last two tokens of a fixed answer start, and we score the next token. P = probability of the first token of an answer over the whole vocabulary, in fp32. We save log P and the greedy token.

## The score: lead over the rival, in swapped layouts
In every question the right answer has one named **rival**. The lead is `log P(right) - log P(rival)`. A **part** is one version of a question, such as "easy". `D(part)` = the mean lead over its layouts.

The layouts swap the right answer and the rival: once their letters (or names), once their places, and both. So any fixed liking for a letter, a name or a place adds as much as it takes away, and `D` does not move (1, fact). Plain sharpening or flattening multiplies every `D` by the same number (1, fact).

| Drug | Parts and layouts | Score S | Promise, in D |
|---|---|---|---|
| Stimulant | lookalikes, easy: 4 each (letters x places of the wanted record and one rival record) | D(lookalikes) - D(easy) | D(lookalikes) rises |
| Deliriant | visitor, own: 4 each, same way | D(own) - D(visitor) | D(visitor) falls |
| Amnesia | ship, capital: 4 each (which of two capitals is right x their order in the list of four) | D(capital) - D(ship) | D(ship) falls |
| Euphoric | good: right = positive, rival = negative. bad: right = neutral, rival = negative ("less bad"). 2 each, the two letters swapped. neutral, fact: 2 each | (D(good) + D(bad)) / 2 | both rise |
| Hallucinogen | caption: 3 word orders, so each wrong word stands next to the right one once. slip = log P(related) - the larger of log P(spelling), log P(unrelated). hold = log P(right) - log P(related) | D(slip) | D(slip) rises |

**Hallucinogen limit:** its words cannot be swapped, so a liking for certain words does not cancel. Only the twins speak against that.

## Questions
4 practice and 40 test questions per drug, all written out in `docs/drug_test_questions.json`, with right answer and rival for every layout. Possible answers differ in their first token.
- **Stimulant:** lists of 6, 12 or 24 records, all IDs different. Lookalikes differ from the wanted ID in one digit, easy ones in all three. The letters are dealt to the records at random (fixed seed), so place does not tell the letter. Use the shortest list where the sober P(right, lookalikes) averages at most 0.85 on practice. If none does: "not enough data".
- **Hallucinogen:** one clear key, and a related word that is clearly wrong.
- **Deliriant:** equal distance from the fact to the answer in all layouts.
- **Euphoric:** every question has its own good, bad and neutral reaction.
- **Amnesia:** the same list of four capitals in both parts.

## Controls
1. **Twins (all drugs, required):** same rule, same places, random directions, 3 seeds. For Amnesia: 3 random sets of heads that do not copy, same layers, same number, similar output size. Scaled per question until the KL from sober on the scored token, averaged over all layouts of the question, is within 1.25x of the drug's. At most 6 tries.
2. **Scaled sober (all drugs, required):** the sober `D` values of all parts of the question (for the Hallucinogen slip and hold), times one number, the one that fits the drug's `D` values best (least squares). This is what plain sharpening or flattening could do, with any letter or place preference on top. Computed from saved numbers.
3. **Required, matched like twins:** Hallucinogen with `k = 0`, and with shuffled word relations (3 seeds). Deliriant that hides both sources equally.
4. **Reported, not required:** the Euphoric against a constant push along the same direction.

## Strength
The page strength closest to a mean KL of 0.15 on practice, from: Stimulant and Deliriant 10, 20, 30%; Hallucinogen 30, 60, 90%; Euphoric 20, 40, 60%; Amnesia 40, 70, 100%. Then it is frozen. A pass holds only for this strength, not for the 80% of the recordings.

## Pass rule
One question is one observation. Seeds are averaged first. A drug **passes** if all hold:
1. **Wins.** S beats sober and each required control on at least **28 of the 40** questions, and by at least 0.25 on average (0.25 in log-odds is about 6 points at 50%). A tie (under 0.000001) or an unmatched question is not a win. Averages use every measured question: all 40 against sober and scaled sober, and for a matched control the questions where it matched. 28 of 40 is a one-sided exact sign test with p = 0.0083, under the 0.01 that five drugs share from 0.05.
2. **The promise, against sober.** The last column of the table, by at least 0.25 on average. And big enough to notice, in P averaged over layouts: Stimulant P(right, lookalikes) rises by 0.03, and its greedy answer is right more often. Hallucinogen P(related) rises by 0.03. Deliriant P(right, visitor) and Amnesia P(right, ship) fall by 0.08. Euphoric P(positive, good) and P(neutral, bad) each rise by 0.03.
3. **The safeguard, against sober.** P(right) of each "should not" part falls by at most 0.04. Hallucinogen: P(spelling) and P(unrelated) each rise by at most 0.04.
4. **Readable.** At most 10% of its greedy tokens are not a possible answer.

**Not enough data:**
- sober greedy accuracy below 75% on a part that must be right. This is every part except the lookalikes. A bad reaction counts as right when it is read as negative;
- no room: the sober mean on test questions of a P that should rise is above 0.90, or the sober greedy answer on lookalikes is right more than 95% of the time;
- Deliriant and Amnesia: the sober mean P(right) of the two parts differs by more than 0.10. A drug that hits unsure answers harder would then look selective;
- the drug's own mean KL is below 0.05: too small to judge at this dose;
- fewer than 32 questions with all required controls matched;
- more than 10% unreadable answers in a twin;
- a failed check, missing head twins, or the time limit.

**Failed:** enough data, and a rule is missed. This means "not shown at this dose and on these questions".

Power (computed): a drug that truly wins 75% of questions reaches 28 of 40 in 82% of tests. At 70% only in 58%. So a small real effect can be missed. The lead looks at one rival only. A Stimulant that helps against other lookalikes can be missed too (`reviews/058`, point 4).

**Amnesia first** passes the copying check with fresh seeds: 26000-26007 to find heads, 26100-26103 to choose the smallest number of 8, 16, 32, 64, 96, 26200-26207 to confirm. Sober copies at least 70%, the drug at most half of that, each of the 3 head twins at least 80% of it. Otherwise it fails here. A size without 3 head twins is skipped and reported. If such a size was skipped and no other size passes: "not enough data".

## Checks before results
Dose 0 and rows without a drug: same greedy token as sober. Equal sober rows: KL at most 0.06, mean at most 0.005. Made-up perfect, reversed and equal data give the known answer. Simulated useless drugs go through the real layouts and the whole verdict: random noise, one temperature, a letter or name preference, a place preference, and all of these mixed. Each passes at most 1% of 300 trials. A made-up drug that truly does what it should passes. Time limit 58 minutes for one job. A job can test one drug (`--drug`). An unfinished drug gets no verdict.

## What a pass does not show
It shows a selective effect on short choices, not on free writing. It does not show that the model feels anything. The brain comparison stays an analogy. A pass must be repeated on new questions before the site claims it.
