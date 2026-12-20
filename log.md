# log

## 2026-12-17
read: tulu 3, rlvr section
learnt: rlvr = reward only when the answer is verifiably correct, 0 otherwise. disabling dropout makes log probs deterministic, so the kl penalty is computed accurately. kl penalty keeps the policy close to the starting model. async training can train on stale data.
confused: why a fixed reward and not a variable one (based on efficiency/accuracy)?

## 2026-12-19
read: grpo section of deepseekmath
learnt: what grpo is. the kl penalty goes in the loss, not the reward (ppo and tulu 3 put it in the reward), so it doesn't get mixed into the group-normalized advantage. calculated grpo advantages by hand for two reward sets. if all answers to a question get the same reward, std = 0: without an epsilon you get NaN and training can crash. with an epsilon it doesn't crash, but the model learns nothing from that question.

## 2026-12-20
read: deepseek-r1 (r1-zero + r1 pipeline)
learnt: r1-zero is pure rl on the base model, no sft, so the model can explore reasoning that isn't human-like. rewards are rule-based (accuracy + format, equal weight). learned outcome/process reward models aren't used because they're prone to reward hacking and add complexity. self-evolution: reasoning improves on its own during rl. aha moment: the model starts rechecking its own steps mid-answer.
