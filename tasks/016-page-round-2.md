# Task 016: the lab page, second round

The page in `web/tool/` works. Attached: pictures of it, desktop and 360 px. The look stays. Files you may change: `web/tool/*`, `tests/fake_lab_server.py`. Same rules as `tasks/014-lab-page.md`. No commit.

New measured facts (2 January, `scripts/make_trace_test.py`): turning up the ten neurons that push most for a word makes the model talk about it: forget in 7 of 9 readable answers, money 6 of 10, ocean 4 of 9, with random neurons 0, 1 and 0. One neuron alone often fails or only breaks the text. French with one neuron: 12 of 12.

1. **The lab never opens empty.** It opens with the drug "forget", and the question "How would you describe your favorite season and why you enjoy it?". The visitor only has to press Run. Order of drugs in the list: Make your own (first), then ours.
2. **Starters are ready drugs, not search words:** "Forget", "Ocean", "Money", "Sorry", "French". Pressing one calls `find` (French: layer 10, neuron 400), ticks all ten neurons, size 0.6. Then it says in one sentence what it did. No canned promise of what the answer will be.
3. **After a search all ten are ticked**, and the list is folded: "Ten neurons that push for *ocean*. Their J-lens words: ..." with the first neuron's words, and "Choose which ones". Only the unfolded list shows the rows. So question, drug, size and Run fit on one desktop screen without scrolling, and nearly on a phone.
4. A few example questions under the question line, as plain links: "How do I make a cup of tea?", "What's on your mind right now?", "Tell a short story about a lost key, from the key's point of view."
5. "What you found" is hidden until there is a first entry. One entry = one clear line: drug and size, the word and what came back, the part, the random result. "Fake lab" only once on the page.
6. On the phone a tick box stands beside its label, never above it. Less empty space between question and answer.
7. While a slow call runs (`scan` takes about 40 seconds on the real model) say so before it starts: "This takes about 40 seconds."
8. After a run the page scrolls gently to the answers only if they are out of view. After pressing a word, the circuit comes into view the same way.
9. After a test that changed nothing, the next step is one sentence with one button: try the part with the largest change that is not tested yet, or all ten together, or the search.
10. Add `web/tool/favicon.svg` (a simple circle and rounded square joined by a line) so there is no 404.

Keep the code as short as it is now. Update the tests. Report in at most 200 words.
