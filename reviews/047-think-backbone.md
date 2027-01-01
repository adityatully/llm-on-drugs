**The backbone should be one experiment that gets deeper as you interact with it.** Keep the question at the top, the answer as the main event, and the circuit directly underneath. Making a drug changes the question area. Tracing changes the circuit area. Testing adds to the findings below. The visitor never has to work out which page to go to next.

I would keep both quiet themes, with Evening as the default.

## 1. One page, two depths

The first visit looks almost exactly like your pictures.

```text
Recorded · Qwen3-8B               Record book    Show me how

         How would you describe your favorite season?

              Neuron 400   [Turn up one neuron ↑]

                 My favorite season is autumn.

                      0 of 64 answers in French
────────────────────────────────────────────────────────────
What happens inside?                J-lens ⓘ   Show all parts

                ○ ─────── □ ─────── ○
          ○ ··· ○ ╲       ╲
                   ╰── ○ ── □ ───── ○

────────────────────────────────────────────────────────────
Test the circuit
What you found
What is real here?
```

**Always visible while scrolling:** a thin header with Recorded or Live, the current drug, Record book and help. During tracing, the selected word joins the header. Everything else can scroll away.

Move the theme choice to the bottom. It currently occupies the first place people look for navigation.

**High confidence.** The risk is a crowded phone header. Keep the question and strength in the page itself.

## 2. Teach through the French case

Give the visitor one instruction beside the relevant object at a time.

1. **Turn up one neuron.** The answer changes and the measured circuit builds once.
2. **Press Head 27.** Its card explains what was measured. Introduce J-lens hints when a neuron is selected.
3. **Hold the 53 later parts still.** Show the result beside the random comparison.
4. **Try your own question.** Open the editable experiment in place.

The most interesting sentence in this recording is **“English came back, but autumn became spring.”** That teaches what a repair can and cannot establish.

Explain the fixed push used in both group tests alongside their results. The recording has no individual word repairs. Save that lesson for a case that actually has them.

Hints disappear after use. Skip and Show me how remain available.

**High confidence.** The exceptional French result could set unrealistic expectations. Say explicitly that most single neurons do much less.

## 3. Let the question area become the bench

```text
Live · Qwen3-8B                         Record book    Help

[ Ask a question…                                     ]
[ Deliriant ▾ ]   Strength ───●────   [Edit drug]   [Run]

Normal                         With Deliriant
────────────────────────       ────────────────────────
The full answer                The full answer with
in readable type.              one word underlined.

                    Press a word to trace it.
```

Offer the existing drugs and editable groups first. Open search, individual neurons, rules and timing inside **Edit drug**. Changing strength updates the recipe. Only Run spends GPU time.

Keep the large typography for short answers. Longer answers become two comfortable reading columns. On phones, stack them with clear headings and keep the drugged answer nearest the circuit.

**High confidence.** Long answers could bury the circuit. Once a word is selected, bring its surrounding sentence and the circuit together.

## 4. Make the word the entrance to the circuit

Underline the word that surprised the sober model most. Let people choose another.

```text
Why did it write “…”?             Normally expected “…”

Changed most                                  Show all
          ○ ··· □ ··· ○
             ╲     ··· □

Head … · Layer …                   [Test this part]
Readers   Writers   J-lens hints

                      Selected part       Random part
Word after repair          …                   …

What you found
```

Start with a handful of the roughly ten suspects. Use the existing shapes and quiet layer guides. Separate **Changed most** from **Tested**. A selection gets an outline. A measured repair earns color. A possible connection stays dotted until cutting it changes the word.

The French recording’s measured signal losses need their own explicit legend. They establish a different result from a word-changing cut.

**High confidence.** The danger is making an impressive-looking map imply a discovery before the visitor tests anything.

## 5. Make waiting and failure useful

| Situation | What appears |
|---|---|
| Eight-second run | Answers appear as available. Keep the circuit quiet. “Writing both answers…” followed by “Compare the answers. You can press any word.” |
| GPU allowance exhausted | “You’ve used today’s live time.” Keep the current findings readable and offer recorded cases. |
| Repetition or general damage | Show the actual text. “The answer repeats itself. Try a lower strength.” |
| Repair fails | Keep both outcomes. “Neither part brought the word back.” Suggest another suspect. |
| Random works equally well | “This part did no better than the random one.” |

**High confidence.** Avoid simulated progress and premature conclusions about distributed effects. A failed test only rules out what was tested.

## 6. Give discoveries a home

**What you found** grows underneath the circuit, including unsuccessful tests. End with Name drug, Copy recipe link and Submit finding.

Record book opens a quiet list of our recorded cases followed, eventually, by reviewed submissions. Each entry opens the same experiment layout with its evidence status. Recorded controls replay measured conditions. Editing a recipe explicitly enters Live mode. Never silently substitute a recording for a live answer.

**Medium confidence.** People may mistake a recipe link for a saved conversation. Explain that prompts are not stored.

## Outside requirements

None needed. I would leave dose painting undecided.

## The first three changes I would make

1. **Turn the French recording into the guided first visit**, ending with the autumn-to-spring lesson.
2. **Design the editable question and two-answer comparison**, including waiting and exhausted GPU time.
3. **Redesign the circuit around one selected word**, with paired repairs and findings immediately beneath it.