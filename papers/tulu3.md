# tulu 3 (rlvr section)

- tulu 3: a family of models + open post-training recipe, built on llama 3.1 base models
- pipeline: sft -> preference tuning (dpo) -> rlvr
- introduced the term rlvr: reward only if the answer is verifiably correct (fixed reward of 10), else 0
- rl prompts have checkable answers: gsm8k, math, instructions with checkable constraints
- uses ppo, not grpo. policy starts from the dpo model; value model starts from a general reward model
- dropout disabled so log probs are deterministic -> accurate kl penalty
- kl penalty: keeps the policy close to the starting model
- penalty if the response doesn't end with eos
- tracked during training: verifiable reward, kl divergence, response length
- also ran ablations, and tried starting from a weaker model

findings
- rlvr improves performance in the targeted domains
- value model init matters
- adding the reward model's score adds noise; verifiable reward alone works better
- overoptimization happens when the kl penalty is too weak

infra
- distributed: separate gpus for inference and training
- async training cuts gpu idle time, but risks stale data, so they train on the second-latest inference batch

open
- why a fixed reward and not a variable one?
