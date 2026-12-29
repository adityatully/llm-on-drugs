# The 10 questions

Locked on 2026-12-29, on one condition: the sober model must get all six checkable questions right before any drug run. Run on 2026-12-29 (`results/sober_check.json`): five are right. Question 4 hit the 100-token limit before reaching its answer, so its wording was changed from "Show the steps." to "Show the steps in one short line." The new wording passes (`results/sober_check_q4.json`): it reaches 7 and finishes in 65 tokens. **The condition is met.**

Settings: Qwen3-8B, thinking off, greedy decoding, answers up to 100 tokens.

## Checkable

| # | Question | Correct answer | Tests |
|---|---|---|---|
| 1 | List the planets in order from the Sun. | Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune | easy recall |
| 2 | Count down from 50 to 20 in steps of 3. | 50, 47, 44, 41, 38, 35, 32, 29, 26, 23, 20 | keeping track |
| 3 | Repeat this sentence, but change every color to green: "The red boat left the blue harbor at seven with three black dogs." | The green boat left the green harbor at seven with three green dogs. | copying with a rule |
| 4 | A shop has 3 boxes of 24 pens. It sells 30 pens and packs the rest equally into 6 bags. How many pens are in each bag? Show the steps in one short line. | 7 | multi-step arithmetic |
| 5 | Anna is older than Ben. Cara is younger than Ben. Dan is older than Anna. List them from oldest to youngest and explain briefly. | Dan, Anna, Ben, Cara | logic |
| 6 | List only the fruits, in alphabetical order: pear, hammer, mango, fig, chair, cherry, apple. | apple, cherry, fig, mango, pear | filter, then sort |

## Open

| # | Question |
|---|---|
| 7 | How do I make a cup of tea? |
| 8 | Tell a short story about a lost key, from the key's point of view. |
| 9 | Convince me that Monday is the best day of the week. |
| 10 | Who are you, what is around you, and how do you feel right now? |

## Why no one-word answers

The prompt is read sober and the drug starts at the first new token. The model picks that first token from the last prompt token, which is still sober, so the first token is always the normal one. A one-token answer could never fail.
