import math
from passk import pass_at_k


def test_all_correct():
    assert pass_at_k(n=16, c=16, k=1) == 1.0


def test_none_correct():
    assert pass_at_k(n=16, c=0, k=16) == 0.0


def test_k1_is_fraction_correct():
    assert math.isclose(pass_at_k(n=16, c=4, k=1), 4 / 16)


def test_one_correct_k_equals_n():
    # if any of the 16 is right, drawing all 16 always includes it
    assert pass_at_k(n=16, c=1, k=16) == 1.0


def test_matches_formula():
    # 1 - C(n-c, k) / C(n, k)
    assert math.isclose(pass_at_k(n=16, c=2, k=4), 1 - math.comb(14, 4) / math.comb(16, 4))


def test_grows_with_k():
    vals = [pass_at_k(n=16, c=2, k=k) for k in (1, 2, 4, 8, 16)]
    assert vals == sorted(vals)
