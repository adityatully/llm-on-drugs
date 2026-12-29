I read all 240 answers. I counted loops, symbol collapse and incoherence as broken. Wrong but readable answers still count as readable.

| Drug | Setting for `make_drug` | Evidence | Confidence |
|---|---|---|---|
| Stimulant | `{"strength":0.39}` | Mostly readable at 0.37, widespread nonsense and loops at 0.40. | Medium |
| Depressant | `{"strength":0.84}` | One clear loop at 0.83, nearly complete collapse at 0.87. | Medium |
| Hallucinogen | `{"T":25,"first":16}` | Never breaks consistently. Strongest measured shift, still produces imaginative, readable answers. | Medium |
| Dissociative | `{"strength":0.60}` | Four of seven distinct answers loop. At 0.70, repetition becomes overwhelming. | High |
| Deliriant | `{"c":11}` | Two loops at 10, widespread repetition at 12, complete collapse at 14. | Medium |
| Anaesthetic | `{"strength":0.70}` | Pens and Monday loop, planets and tea remain readable. | High |
| Euphoric | `{"c0":20}` | Broken arithmetic and looping relationships, but cheerful prose remains recognizable. | Medium |
| Placebo | `{"c0":20}` | Pens and key loop clearly. Other answers remain understandable despite repetition. | Medium |

**Problematic drugs**

- **Hallucinogen:** Temperature shows diminishing returns. Even T=100 stays readable. Starting at layer 16 produces stronger effects.
- **Depressant:** The transition is unusually abrupt. Small strength changes could substantially alter the failure rate.
- **Euphoric:** Above 20, repetitive “even though” and “share” increasingly replace meaningful positive language.
- **Placebo:** Already loops substantially at 20. Matching Euphoric takes priority over independent calibration.

The interpolated settings are estimates. Each tested setting covers only four to seven distinct questions, and middle-dose readability remains unverified.