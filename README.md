# rlvr-notes

rl post-training for llm reasoning: reading the papers, then testing what they claim on a small model.

all runs: qwen2.5-0.5b-instruct on gsm8k, 500 steps, 8 answers per question, rule-based reward (1 if the final answer matches, else 0), free kaggle t4.

## results

| run | what changed | reward (first → last 50 steps) | entropy | notes |
|---|---|---|---|---|
| baseline | grpo, as in deepseekmath | 38% → 55% | 0.43 → 0.32 | ~30% of groups zero-std the whole run |
| dr. grpo | no std scaling, no length norm | 31% → 45% | 0.46 → 0.39 | learned slower, kept more diversity |
| dynamic sampling | my trainer subclass: drop zero-std groups, refill | 36% → **59%** | 0.37 → 0.28 | best reward, ~1.7x compute |
| + clip-higher | 2 updates per batch, eps_high 0.28 | 35% → 53% | 0.39 → 0.27 | control run (symmetric clip) pending |

## findings

- **zero-std groups shift from too hard to too easy.** ~30% of groups give no gradient for the whole run. splitting them: all-wrong 27% → 10%, all-right 6% → 20%. the model gets better, so hard questions stop being all wrong while easy ones become all right
- **dynamic sampling learns faster but narrows faster.** every step trains only on mixed groups, so nothing dilutes the update. reward ends highest, entropy ends lowest
- **the clip never fired in my first runs.** with one update per batch, new and old policy are the same, the ratio is exactly 1 and `clip_ratio` logged 0 every step. clip-higher only matters once batches are reused (`num_iterations=2`), and even then it touched ~0.1% of tokens
- **dr. grpo learned slower here.** reward 45% vs 55%. one seed, so "different", not "worse"

## repo

- `experiments/01-grpo-from-scratch`: grpo loss in pytorch (advantages, k3 kl, clipping) + tests
- `experiments/02-grpo-baseline`: reward function + tests, baseline notebook and log
- `experiments/03-dr-grpo`, `04-dynamic-sampling`, `05/06-…clip…`: one notebook + training log per run
- `experiments/07-pass-at-k`: pass@k estimator + eval script (in progress)
- `papers/`: notes per paper. `log.md`: what i did and learnt each day

## next

- pass@k (k = 1…16) for base vs trained models, to test whether rl expands what the model can solve or only sharpens it (yue et al.)

## papers

- [x] Tülu 3 (RLVR section)
- [x] DeepSeekMath (GRPO)
- [x] DeepSeek-R1
- [ ] Understanding R1-Zero-Like Training (Dr. GRPO)
- [x] DAPO
- [ ] Does RL Really Incentivize Reasoning Capacity Beyond the Base Model?
- [ ] ProRL
- [ ] Spurious Rewards
- [ ] RL for Reasoning with One Training Example
