# Design direction (2 January 2027)

The user: "the design is so shit that I myself can't navigate through the website", then "find motivations even from unrelated fields and just fix this mess". Three Codex agents searched separately (physical products and museums, games, explainers). `tasks/024-navigation-rd.md`, this file is the result.

**The problem:** the page never told people their next move. About 15 things to press before anything happened, and every result appeared further down.

**What we take, and from where** (pages opened by the agents; they read text and controls, they could not see the layout):

| From | Mechanism | Here |
|---|---|---|
| GOV.UK visa checker | one question per page | one action per screen |
| MoMA audio guide | "1 / 8" and the artwork's name stay visible | the four steps and the drug stay visible |
| Cleveland Museum, Pintoricchio Magnified | the same painting, magnified, then its inner layers | the same picture of the model on every screen |
| Mechanical Watch (Ciechanowski) | one object that you open | the chosen word stays, its parts open beneath |
| Ableton Learning Music | a ready task first, free play later | a ready question, your own question in More |
| LEGO Pick a Brick | search in the set, then search everything | ten suspects, then all 1,188 |
| Seeing Theory | one coin, then 100 coins | one repair beside 20 random ones |
| Quick, Draw! | a failure is also a good ending | "It still says “very”" is a real result |

**The path:** Choose → Compare → Look inside → Result → again. Everything else is in More.

**The one visual idea:** a plate from a science book, printed on dark ink-green paper. It shows all 1,188 parts of the model. It is always there, and each step draws on it.

**Colors, Evening:** background #18231F, raised #22312C, text #ECE8DC, second text #A9B8AF, quiet marks #5F736A.
**Paper:** background #F1EBDD, raised #FAF6EC, text #26322D, second text #56655D, quiet marks #8C988F.
**One muted ink per drug (Evening / Paper):** Euphoric #E5AB80 / #9A5429, Hallucinogen #C9A6CF / #78507F, Stimulant #D3C47C / #74661C, Deliriant #8FC0B8 / #2F6E66, Placebo #BDB9AC / #66635A, word push #A9BBD6 / #4A6083. The page's accent is the ink of the chosen drug.
**Type:** the model's words in Source Serif 4, ours in Instrument Sans (system fallback). Large titles, few sizes.

**Risks the agents named:** a beautiful circuit looks like proof, so parts stay "suspects" and keep an outline until a test earns the color. Four screens can bore people who return, so the header jumps and More holds the rest.

**Cold reading (three fresh Codex agents, pictures only, no explanation):** all three pressed what we wanted on screens 2 and 3 and knew how to go back. They got stuck on words: "suspects", "random group", and whether it was real. We rewrote those lines. This is a cheap check, not a test with people.

**What they still want, not built:**
- More interesting words to press. "here" is dull, "joy" and "excited" would be better. Recordings hold three words per answer, so this needs a new recording on the GPU.
- The picture should show more of what the change does when the button is pressed.
