# Neuroscience review of docs/drugs.md, draft 1

By a Claude subagent, abstracts only. This is a **summary**, not the full report, with what we did about each point.

| Finding | Decision |
|---|---|
| Hallucinogen as noise cannot be tested against its placebo, and is the weaker match. Suggests spreading to related meanings (about 60% sure it beats flatter attention) | Adopted, with an added similarity term. Noise is now its placebo |
| Stimulant: the MLP change is sharper gating, not higher gain. "Strong" is too high | Added a capped gain. Now "fair" |
| Dissociative: sources show a weak, noisy signal at all delays, not fading with distance | Replaced fading with flatter, noisier attention |
| Dissociative: the rise in pyramidal firing is missing | Not modelled, stated in the doc |
| Anaesthetic: neurons also fall silent in windows, and higher areas lose more | Added silent windows and growth with depth. Now "fair" |
| Euphoric: a constant shift contradicts the "no effect on neutral" result | Partly accepted. Added the emotion-dependent part, but kept a small constant shift, because the same study reports a changed mood |
| Depressant: the source supports lower gain more than a threshold | Gain is now the main effect, plus a small threshold |
| Deliriant: the old prediction also fits other drugs, and scopolamine impairs working memory | New prediction, plus a small effect on own words |
| Several citations are models or narrower than stated | Wording fixed |
