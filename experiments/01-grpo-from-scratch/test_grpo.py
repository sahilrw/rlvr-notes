import torch
from grpo import group_advantages, kl_k3, grpo_loss


def test_advantages_mixed_group():
    # unbiased std (n-1), same as torch.std default and TRL
    a = group_advantages(torch.tensor([1.0, 0.0, 0.0, 1.0]), group_size=4)
    assert torch.allclose(a, torch.tensor([0.866, -0.866, -0.866, 0.866]), atol=1e-3)


def test_advantages_two_groups_are_independent():
    a = group_advantages(torch.tensor([1.0, 0.0, 5.0, 3.0]), group_size=2)
    assert torch.allclose(a, torch.tensor([0.707, -0.707, 0.707, -0.707]), atol=1e-3)


def test_advantages_all_same_reward():
    a = group_advantages(torch.tensor([1.0, 1.0, 1.0, 1.0]), group_size=4)
    assert not torch.isnan(a).any()
    assert torch.allclose(a, torch.zeros(4))


def test_kl_zero_when_policy_unchanged():
    lp = torch.randn(2, 5)
    assert torch.allclose(kl_k3(lp, lp), torch.zeros(2, 5))


def test_kl_never_negative():
    torch.manual_seed(0)
    assert (kl_k3(torch.randn(8, 16), torch.randn(8, 16)) >= 0).all()


def test_loss_zero_when_advantages_cancel():
    lp = torch.randn(2, 4)
    loss = grpo_loss(lp, lp, lp, torch.tensor([1.0, -1.0]), torch.ones(2, 4), beta=0.0)
    assert torch.allclose(loss, torch.tensor(0.0), atol=1e-6)


def test_padding_is_ignored():
    lp = torch.randn(1, 4)
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    garbage = lp.clone()
    garbage[0, 2:] = 100.0
    adv = torch.tensor([1.0])
    a = grpo_loss(lp, lp, lp, adv, mask)
    b = grpo_loss(garbage, lp, lp, adv, mask)
    assert torch.allclose(a, b)


def test_clipping_stops_gradient():
    # ratio far above 1 + clip_eps with a positive advantage: no push further
    old = torch.zeros(1, 3)
    lp = torch.full((1, 3), 1.0, requires_grad=True)  # ratio = e ~ 2.7
    grpo_loss(lp, old, old.clone(), torch.tensor([1.0]), torch.ones(1, 3), beta=0.0).backward()
    assert torch.allclose(lp.grad, torch.zeros(1, 3))
