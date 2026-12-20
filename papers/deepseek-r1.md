# deepseek-r1

- goal: improve reasoning with rl instead of human-annotated reasoning, which limits scale, adds human bias and stops the model exploring non-human-like reasoning

r1-zero
- pure rl (grpo) on the base model, sft skipped
- rule-based rewards: accuracy (final answer vs the ground truth answer) + format (reasoning inside think tags), equal weight
- no outcome/process reward models: prone to reward hacking, add complexity
- self-evolution: reasoning improves on its own during rl
- aha moment: the model starts rechecking its own steps
- exploration: reward only checks the final answer + format, not the reasoning. whatever reasoning path reaches the right answer gets pushed up, so good reasoning gets selected indirectly
- limit: rl can only make reasoning paths the base model can already sometimes produce more likely, it doesn't create new ones
- problems: language mixing, poor readability

r1 (fixes r1-zero)
- cold-start data first, then rl to improve language consistency and the conversational thinking process
- then rejection sampling + sft
- helpfulness and harmlessness reward models; chosen/rejected responses kept at comparable lengths to avoid length bias
- safety reward model trained on safe/unsafe labels
- rl stage 1: lr 3e-6, very low kl coefficient. language consistency reward: slightly worse performance, but closer to human preference
- rl stage 2: diverse prompts, rule-based rewards where possible, mostly the same settings as stage 1 except temperature 0.7

distillation
- small models trained on r1's outputs beat small models trained with rl directly. a small model rarely gets hard problems right, so many groups are all wrong (zero std, no gradient). distillation gives it good reasoning on every token
