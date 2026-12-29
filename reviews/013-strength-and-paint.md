**High — `drugs/engine.py:260`, `scripts/step1_answers.py:61`, `scripts/tune_strengths.py:43`**  
Surprise includes an unreturned token. On tiny bf16, the answer `[117]` received 3.8207 nats for token 89, even when 89 was EOS. Token 117’s actual surprise was 3.8337. Both scripts average the extra prediction. `tests/test_engine.py:154` explicitly skips it. Compute surprise for emitted tokens using the prompt logits followed by preceding shadow logits, or exclude the final prediction from both means and document the omitted first token.

**High — `scripts/first_test.py:106–108`**  
The near-tie check accepts an arbitrary wrong token. With reference logits `[10, 9.9, -20]`, selecting token 2 passes because the top-two gap is 0.1. Premature EOS can pass similarly. Compare the reference winner’s logit against the actual engine choice, including EOS.

**High — `scripts/first_test.py:80–94`**  
The replacement check removes every acceptance threshold on batched scores. A broken shadow row producing finite but incorrect logits can pass single-row equality and corrupt all surprise and KL measurements. Compare every sober row against Transformers with the same batch size and cached decoding, including the production 17-row shape.

**Medium — `scripts/step1_answers.py:44`, `drugs/mechanisms.py:254`**  
Independent settings silently invalidate the Euphoric placebo control. Setting only Euphoric strength to 0.5 produced first-step push norms of 0.3426 versus 0.6849 on tiny bf16. Inherit Euphoric’s strength and size parameters for Placebo, or reject mismatched configurations before loading the model.