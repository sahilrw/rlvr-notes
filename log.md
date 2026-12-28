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

## 2026-12-23
did: first grpo run. qwen2.5-0.5b-instruct on gsm8k, 500 steps on a kaggle t4, rule-based reward
- reward went up from 38% to 55% (first vs last 50 steps). the model started getting right answers it used to get wrong
- zero std stayed at ~30% the whole time. early on the wasted groups are likely all wrong (too hard), later likely all right (too easy), so the total stays flat. not confirmed yet, the log doesn't split the two
- length went down a bit (189 -> 176 tokens). answers cut off at the limit score 0, so the model learnt to finish within it (clipped answers 25% -> 15%). answers that finished on their own also got slightly shorter (169 -> 163)
- entropy went down (0.43 -> 0.32): less variety in answers. similar answers -> same reward in a group -> zero std -> no gradient
next: log all-wrong vs all-right groups separately

## 2026-12-24
read: dapo
learnt: 4 fixes on top of grpo. clip-higher: the clip limits growth relative to the old prob, so it mostly restrains low-prob tokens. raising only the upper clip lets them grow faster, keeps entropy from falling, keeps diversity. dynamic sampling: oversample and drop std 0 groups so every prompt gives a gradient. token-level loss: long responses aren't underweighted. overlong shaping: mask truncated samples or ramp a penalty near max length instead of a flat penalty.
3 of the 4 fixes target what my baseline run showed: entropy dropping, ~30% zero-std groups, answers cut off at max length.

## 2026-12-24
did: run b, dr grpo (loss_type dr_grpo, no std scaling). everything else same as the baseline
- reward 31% -> 45% (first vs last 50 steps), lower than the baseline's 55%
- zero std fell (35% -> 25%), entropy fell less (0.46 -> 0.39), length went up (177 -> 188), clipped answers stayed at ~24%, kl flat at ~0.04
- why it learned slower: without the std division the advantage isn't scaled up, so updates are smaller and learning slower at the same lr. one seed, so not "worse" yet

## 2026-12-25
did: run a, dynamic sampling. wrote a grpo trainer subclass: drop groups with std 0, refill with new questions (max 3 retries). everything else same as the baseline
- reward 36% -> 59%, best of the three runs. clipped answers 22% -> 12%
- zero std hypothesis confirmed: all-wrong groups 27% -> 10%, all-right 6% -> 20%, total stays ~30%. the model got better, so hard questions stopped being all wrong while easy ones became all right
- entropy fell the most (0.37 -> 0.28). in the baseline ~30% of groups had zero std, they still count in the loss average and dilute the update. dynamic sampling replaces them with mixed groups, so every step pushes the model towards correct answers and sharpens it faster
- cost: ~1 retry per step, 4h40m vs ~2h45m. part of the gain is more compute. one seed
next: dynamic sampling + clip-higher (epsilon_high 0.28), to see if entropy holds
