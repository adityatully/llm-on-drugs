# Task 030: version 3 of the drug test

`docs/drug_test.md` is now version 3. The idea changed: swapped layouts cancel letter and place preferences, so the letter control and the entropy temperature control go away. Read it in full, then `reviews/057-drug-test-code-second.md`.

Update the four files of task 028 to match it exactly. Same limits: no GPU, no ssh, no download, no commit, no other files, no new features. **Delete** code that version 3 no longer needs (`letter_controls`, `temperature` and their tests). The result should be shorter than now.

Details:
- Save `log P` straight from `log_softmax` in fp32, never the log of a saved P. No clipping.
- The JSON stores `right` and `rival` per layout (Hallucinogen: the four roles). Keep the reviewed sentences, clues and word sets. A swap changes only the two swapped things, nothing else in the text. Test this for every question.
- Deal the Stimulant letters with a fixed seed. The rival is a random other record of the list, a different place and letter across questions.
- Euphoric "bad": promise is neutral over negative. Accuracy and the saved key for this part are "negative".
- Deliriant: equal token distance in all 8 layouts.
- Head twins: fix point 5 of the review (sampling that finds sets when they exist, and the skipped-size rule).
- Checks: a mixed null = any positive temperature, any letter vector and any place vector together. It must equal the scaled-sober control up to rounding for the four swapped drugs. Repeat the cases of points 1 to 3 of the review. Point 4's drug (pushes down the strongest wrong answer) is a real improvement and should now be able to pass if the rival is among the answers it pushes down. Say what you find.
- Estimate the GPU minutes again with the new number of layouts. If the worst case is above 50 minutes, say so, do not cut questions.

Run the new tests and the full suite with `.venv/bin/python -m pytest`. End with: what changed, lines before and after, test output, anything in the document that is wrong or cannot be computed.
