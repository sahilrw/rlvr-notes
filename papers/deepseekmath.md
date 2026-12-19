# deepseekmath (grpo)

- 7b model for math reasoning. 51.7% on MATH without tools or voting, 60.9% with self-consistency over 64 samples. approaches gpt-4 / gemini-ultra
- two reasons: ~120b math tokens mined from common crawl with an iterative classifier pipeline, and grpo
- still uses a learned reward model for rl, not a rule-based check (r1 later switches to rule-based)

ppo vs grpo
- ppo trains a value model alongside the policy as a baseline (reduces variance). it's usually as big as the policy, so heavy on compute and memory
- the per-token kl penalty (in the reward) is what stops overoptimizing the reward model. separate from the value model
- grpo drops the value model: samples a group of answers per question, baseline = group mean
- advantage = (r - mean) / std of the group

kl
- grpo puts the kl directly in the loss, not the reward, so it doesn't complicate the advantage calculation
- estimator: x - log x - 1 where x = pi_ref / pi_theta. never negative (log x <= x - 1), 0 when the policy hasn't moved
- the plain -log x is correct on average but can be negative per token, so it's noisier

supervision
- outcome: one normalized reward per answer, every token gets the same advantage
- process: a reward after each reasoning step, a token's advantage = sum of normalized rewards of the steps from there on
- iterative rl: retrain the reward model as the policy improves

by hand
- [1,0,0,1] -> mean 0.5, std 0.5 -> advantages [1,-1,-1,1]
- [1,1,1,1] -> std 0 -> 0/0 = NaN. with epsilon: all 0, no gradient from that question. same for all wrong
- fixes: drop those groups (dapo dynamic sampling), filter questions by difficulty, bigger groups, graded/process rewards, hints on hard questions
- dr. grpo drops the std, which avoids the NaN but still gives 0 advantage here

open
- where does the difficulty bias from dividing by std show up in practice? (dr. grpo)
