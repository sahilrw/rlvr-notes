# log

## 2026-12-17
read: tulu 3, rlvr section
learnt: rlvr = reward only when the answer is verifiably correct, 0 otherwise. disabling dropout makes log probs deterministic, so the kl penalty is computed accurately. kl penalty keeps the policy close to the starting model. async training can train on stale data.
confused: why a fixed reward and not a variable one (based on efficiency/accuracy)?
