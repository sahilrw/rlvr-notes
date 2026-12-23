import torch


def group_advantages(rewards: torch.Tensor, group_size: int, eps: float = 1e-4) -> torch.Tensor:
    """rewards: (B,), consecutive blocks of group_size answers to the same question. returns (B,)"""
    g = rewards.view(-1, group_size)
    m = g.mean(dim=1, keepdim=True)
    s = g.std(dim=1, keepdim=True)
    return ((g - m) / (s + eps)).view(-1)


def kl_k3(logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """per-token kl estimate. logp, ref_logp: (B, T). returns (B, T)"""
    log_r = ref_logp - logp
    r = torch.exp(log_r)
    return r - 1 - log_r


def grpo_loss(
    logp: torch.Tensor,        # (B, T) current policy log probs of the sampled tokens
    old_logp: torch.Tensor,    # (B, T) policy that sampled them
    ref_logp: torch.Tensor,    # (B, T) reference model
    advantages: torch.Tensor,  # (B,)
    mask: torch.Tensor,        # (B, T) 1 for completion tokens, 0 for padding
    clip_eps: float = 0.2,
    beta: float = 0.04,
) -> torch.Tensor:
    ratio = torch.exp(logp - old_logp)
    adv = advantages.view(-1, 1)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv
    obj = torch.min(unclipped, clipped)
    per_token = obj - beta * kl_k3(logp, ref_logp)
    return -(((per_token * mask).sum(dim=1) / mask.sum(dim=1)).mean())
