# Run format, version 1

The contract between the model code and the page. It changes only with the user's yes. Changed on 2026-12-30: visitors paint the dose on the words of the normal answer, so the 64-number curve is gone (approved by the user, who left the details to me).

## One finished run (JSON)
```json
{
  "format": 1,
  "prompt": "How do I make a cup of tea?",
  "drug": "hallucinogen",
  "seed": 0,
  "normal":  {"tokens": ["Boil", " some"], "paint": [0.0, 0.4]},
  "drugged": {"tokens": ["Boil", " the"], "dose": [0.0, 0.4]},
  "change":  {"shape": [2, 36, 33], "max": 3.0, "data": "base64, one unsigned byte per number"},
  "repairs": [{"layer": 24, "part": 18}],
  "seconds": 6.2
}
```

| Field | Meaning |
|---|---|
| `drug` | `stimulant`, `depressant`, `hallucinogen`, `dissociative`, `deliriant`, `anaesthetic`, `euphoric` or `placebo` |
| `normal.paint` | one number from 0 to 1 per normal token, as painted. All pieces of one word get the same number. `paint[0]` is always 0: the sober model chooses the first word, so the page must show it as not paintable. |
| `tokens` | text pieces. Joined, they give the exact answer. A piece can be empty, when one character is split over two tokens. The end-of-answer token is left out. The two answers can have different lengths. |
| `drugged.dose[i]` | the dose in the step that **chose** drugged token `i`. It equals `paint[i]`, or 0 past the end of the normal answer. So a painted position is the first position that can change. |
| `change` | `[T, 36, 33]`, `T` = number of drugged tokens. Row `i` is the step that chose token `i`. Row 0 is all zero (sober). Axis 1 = layer, 0-35 (the page shows 1-36). Axis 2 = part: 0-31 are heads, 32 is the MLP. Rows can be above 0 where the dose is 0, because the model still remembers drugged words. |
| `change.data` | bytes in C order (part changes fastest). `byte = round(255 * min(value, max) / max)`, so `value = byte * max / 255`. Larger values are cut off at `max`. |
| `change.max` | one fixed number for all runs, so colors can be compared between drugs. 3.0 is a placeholder until step 2 measures it. |
| `repairs` | parts set back to normal in this run. Empty in a first run. `"part": null` means the whole layer. |
| `seconds` | time on the server for this run |

`change` = 1 means that the part's output moved by as much as its typical size. It shows where the effect **arrives**, not the cause.

## Live streaming (server-sent events)
Sent in this order. Each event has a JSON body.

| Event | Body |
|---|---|
| `start` | `format, prompt, drug, seed, paint, repairs`, and `change_max` |
| `token` | `row` (`"normal"` or `"drugged"`), `i`, `text`. For the drugged row also `dose` and `change`: base64 of `36 x 33 = 1,188` bytes |
| `done` | `seconds` |
| `error` | `message`, safe to show to a visitor. Nothing follows it. |

- For each row, `i` counts up from 0 without gaps. A row that has finished sends nothing more.
- The page needs the normal answer before anyone can paint. It gets it from a first run without a drug (`"drug": null`, only `normal` tokens). For the example prompts it is saved in advance.
- The server makes both runs with the same batch shape, because bf16 rounding could otherwise change a word of the normal answer.
- Paint goes by position, not by meaning: once the drugged words differ, painted word 20 is simply the 20th word.
- Joining all events gives exactly the finished run above.

## Fake data
`web/fake_run.json` uses this format with made-up numbers. Its name must keep the word `fake`, and it never appears on the public site.
