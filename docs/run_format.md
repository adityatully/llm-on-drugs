# Run format, version 1

The contract between the model code and the page. After this version is agreed, it changes only with the user's yes.

## One finished run (JSON)
```json
{
  "format": 1,
  "prompt": "How do I make a cup of tea?",
  "drug": "hallucinogen",
  "seed": 0,
  "dose_curve": [0.0, 0.1],
  "normal":  {"tokens": ["Boil", " some"]},
  "drugged": {"tokens": ["Boil", " the"], "dose": [0.0, 0.04]},
  "change":  {"shape": [2, 36, 33], "max": 3.0, "data": "base64, one unsigned byte per number"},
  "repairs": [{"layer": 24, "part": 18}],
  "seconds": 6.2
}
```

| Field | Meaning |
|---|---|
| `drug` | `stimulant`, `depressant`, `hallucinogen`, `dissociative`, `deliriant`, `anaesthetic`, `euphoric` or `placebo` |
| `dose_curve` | always 64 numbers from 0 to 1, as drawn (shortened above) |
| `tokens` | text pieces. Joined, they give the exact answer. A piece can be empty, when one character is split over two tokens. The end-of-answer token is left out. The two answers can have different lengths. |
| `drugged.dose[i]` | the dose while the model reads token `i`. **It first shows in token `i + 1`.** Token 0 is always sober. |
| `change` | `[T, 36, 33]`, `T` = number of drugged tokens. Axis 1 = layer, 0-35 (the page shows 1-36). Axis 2 = part: 0-31 are heads, 32 is the MLP. Row `i` is measured while token `i` is read. |
| `change.data` | bytes in C order (part changes fastest). `byte = round(255 * min(value, max) / max)`, so `value = byte * max / 255`. Larger values are cut off at `max`. |
| `change.max` | one fixed number for all runs, so colors can be compared between drugs. 3.0 is a placeholder until step 2 measures it. |
| `repairs` | parts set back to normal in this run. Empty in a first run. `"part": null` means the whole layer. |
| `seconds` | time on the server for this run |

`change` = 1 means that the part's output moved by as much as its typical size. It shows where the effect **arrives**, not the cause.

## Live streaming (server-sent events)
Sent in this order. Each event has a JSON body.

| Event | Body |
|---|---|
| `start` | `format, prompt, drug, seed, dose_curve, repairs`, and `change_max` |
| `token` | `row` (`"normal"` or `"drugged"`), `i`, `text`. For the drugged row also `dose` and `change`: base64 of `36 x 33 = 1,188` bytes |
| `done` | `seconds` |
| `error` | `message`, safe to show to a visitor. Nothing follows it. |

- For each row, `i` counts up from 0 without gaps. A row that has finished sends nothing more.
- Joining all events gives exactly the finished run above.

## Fake data
`web/fake_run.json` uses this format with made-up numbers. Its name must keep the word `fake`, and it never appears on the public site.
