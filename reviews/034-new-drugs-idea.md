# Redesign the drugs around circuits

**My recommendation:** give each drug a different mental ability to disturb. Find the circuit first. Then intervene. Keep the random Placebo as a scientific control.

**Measured:** four existing attention drugs have similar downstream maps. Echo failed its stronger test. Euphoric barely separated from random pushes at equal KL. These are good reasons to change direction.

## Candidate drugs

All predictions, layer choices, costs and risks below are **guesses**. Papers establish precedents. Exact circuits still need confirmation in Qwen3-8B.

Layers are zero-based. `a` is dose from 0 to 1. `x[4096]` is the residual stream, `z[32,128]` the heads before `o_proj`, `h[12288]` the MLP neurons.

Costs are estimated A5000 minutes for an initial screen of four strengths, eight questions and controls. The previous 192-answer screen took 337 seconds.

| Drug | Intervention and evidence | First 40 words / control / receptor test | Minutes / boring risk |
|---|---|---|---|
| Skip | L18. Replace block output `y` with `y+a(x−y)` where `x` enters the block. [Layer redundancy](https://arxiv.org/abs/2407.09298) | Loses a reasoning step. Compare another equally disruptive layer. Repair downstream MLPs. | 3 / High |
| Noise | L18. Add `0.15a‖x‖r`, fresh seeded Gaussian unit direction each token. [Activation noise](https://arxiv.org/abs/2604.17465) | Sudden unrelated words. Compare fixed direction. Find repairs shared across seeds. | 3 / High |
| Persona | L18. Add `0.05a‖x‖v`, where `v` is the normalized mean difference between playful and formal replies to identical questions. [Persona vectors](https://arxiv.org/abs/2507.21509) | Turns explanations into jokes. Shuffle style labels. Repair later style-sensitive MLPs. | 5 / Medium |
| **Amnesia** | L8–27. Multiply the eight heads scoring highest on `AB…A→B` copying by `1−a`. [Induction ablations](https://arxiv.org/abs/2604.01094) | Forgets an invented name halfway through. Silence equally active noncopying heads. Restore copying heads individually. | 8 / Medium |
| Forget rules | Reject system-prompt interference. Safe substitute: L12–23, subtract `6a` from attention scores to a marked fictional fact in a harmless puzzle. [Retrieval heads](https://arxiv.org/abs/2404.15574) | Forgets one clue. Mask equal-length irrelevant text. Restore retrieval heads. | 5 / Medium |
| **Mood** | L18. For one validated SAE feature, add `a·max(0,P99−f)·d` to `x`. `f` is activation, `d` its decoder vector. Test joy and fear separately. [Qwen-Scope](https://arxiv.org/abs/2605.11887) supplies base-model SAEs. Transfer and features uncertain. | Celebrates bad weather or fears a spoon. Clamp equally frequent features. Repair downstream emotional readers. Exclude flattery from public use. | 15–30 / Medium |
| **Imported dream** | L16. Blend `x←(1−0.2a)x+0.2a·x_fiction` at aligned answer positions from a fixed fantasy story. [Patchscopes](https://arxiv.org/abs/2401.06102) supports representation transfer. | Dragons enter a cooking recipe. Compare factual donors. Repair heads carrying donor concepts. | 5 / Low |
| **Disorientation** | L6–17. Rotate query vectors `[32,128]` using RoPE position `t+3a`. Leave cached keys unchanged. [Positional heads](https://arxiv.org/abs/2410.06205) | Swaps first and last events. Compare equal-angle random rotations. Restore position-sensitive heads. | 6 / Medium |
| Overdose | L18. Compute `y=F(x)`, return `y+a(F(y)−y)`, using separate second-pass cache. [Looped models](https://arxiv.org/abs/2604.11791) offer indirect evidence. | Elaborates or repeats. Compare doubling the original residual update. Repair later blocks. | 5 / High |
| **Language switch** — mine | L24–31. Add `a` times the Spanish-minus-English mean activation difference to 100 most language-selective `h` coordinates per layer. [Language neurons](https://arxiv.org/abs/2507.22608) | Slips into Spanish mid-sentence. Shuffle neurons. Restore language-selective groups. | 10 / Low |
| **Number blindness** — mine | L16–27. Scale 100 neurons most selective for particular operand ranges by `1−a`. [Arithmetic heuristics](https://arxiv.org/abs/2410.21272) | Fluent explanations with absurd sums. Silence equally active unrelated neurons. Restore individual arithmetic groups. | 12 / Medium |

## Best six

All brain matches concern function. None establishes molecular similarity.

| Drug | Brain counterpart | Match |
|---|---|---|
| Amnesia | [Impaired associative memory](https://pubmed.ncbi.nlm.nih.gov/16896962/) | Fair |
| Mood | [Altered emotional interpretation](https://pubmed.ncbi.nlm.nih.gov/22277989/) | Fair |
| Imported dream | [Psychedelic waking imagery](https://pubmed.ncbi.nlm.nih.gov/28386699/) | Weak |
| Disorientation | [Disrupted temporal ordering](https://pubmed.ncbi.nlm.nih.gov/35739096/) | Weak |
| Language switch | [Bilingual language control](https://pubmed.ncbi.nlm.nih.gov/16763154/) | Fair |
| Number blindness | [Parietal arithmetic processing](https://pubmed.ncbi.nlm.nih.gov/38580452/) | Fair |

## Find receptors and pathways

Apply each intervention one part at a time. Replay identical text. Compare equal-length randomized pushes, then match KL separately.

A receptor must respond, repair the predicted behavior and outperform matched controls on unseen questions. Test other drugs for specificity. Trace pathways by restoring individual sender contributions to receiver inputs. Budget another 30–60 minutes per surviving drug.

Compare prompt-only against answer-only dosing on harmless facts. Use independent caches. Test combinations in four conditions: neither, each alone, both. Measure interaction beyond summed effects. Keep multilayer combinations only when they strengthen one specific behavior.

## Test the threshold guess

SiLU has no hard threshold. Record sober gate inputs `g[12288]`. Sweep small positive and negative pushes. Measure activation slopes, sign crossings and behavioral repair. Compare sensitive neurons against matched insensitive neurons controlling for output weight, firing magnitude and layer. Test whether proximity to zero predicts sensitivity on unseen text. Also test attention score margins.

## Does it notice?

Randomize sober, drug and matched noise. Force identical visible text. Stop dosing before asking. Cross actual condition with neutral, truthful and misleading hints. Randomize answer labels. Measure detection accuracy, false alarms and drug identification on fresh questions. [Prior perturbation detection research](https://arxiv.org/abs/2604.17465) motivates this.

Separately test whether it predicts its own harmless arithmetic errors before answering. Compare visible explanations with actual accuracy. Keep thinking disabled. Self-reports cannot establish experience.

**Safety:** reject any setting that weakens refusals. Filter prompts and both answers independently. Keep the challenge benign.

Read-only review. No files changed, GPU runs or paid APIs.