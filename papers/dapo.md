# dapo

- open-source large-scale llm rl recipe, beats deepseek-r1-zero-qwen-32b on aime with 50% of the training steps
- 4 fixes on top of grpo

clip-higher
- ppo/grpo runs showed entropy dropping fast (same as my baseline run)
- the clip caps the ratio new_prob / old_prob, so it limits growth relative to the old probability
- a common token (0.9) can still reach ~1. a rare token (0.01) can only reach 0.012 with eps 0.2, so the clip mostly restrains low-prob tokens
- fix: asymmetric clip, eps_low 0.2, eps_high 0.28. rare/exploratory tokens grow faster, entropy doesn't collapse, answers stay diverse
- eps_low stays at 0.2: lowering it would push tokens to 0 too fast and kill diversity

dynamic sampling
- if every output for a prompt gets the same reward, advantage is 0 -> no gradient from that prompt. fewer effective prompts per batch, noisier gradient
- fix: oversample and filter out groups with std 0, so every prompt in the batch gives a gradient

token-level policy gradient loss
- grpo averages loss per sample, then across samples, so tokens in long responses count less
- token-level: average over all tokens in the batch, so longer sequences have more influence on the update
- a pattern that raises or lowers reward is promoted or suppressed equally, whatever the response length

overlong reward shaping
- responses past max length get truncated. the default is a penalty reward for truncated samples, which adds noise: a good reasoning chain gets punished just for being long
- overlong filtering: mask the loss of truncated samples
- soft overlong punishment: penalty ramps up as length approaches the max, avoids overly long responses
