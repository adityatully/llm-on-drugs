OK TO RUN

All three fixes verified. Matching and stopping use pass 1’s drug KL, both KL values are floored at `1e-9`, and unbracketed search expands from the outermost tested scale.

No new correctness problem found. Scales can repeat at the hard limits (`0.005` or `100`), wasting passes without corrupting the best result. CPU-only synthetic checks passed.