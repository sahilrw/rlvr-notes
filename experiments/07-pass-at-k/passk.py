import math
def pass_at_k(n: int, c: int, k: int) -> float:
    """n samples, c correct. probability that at least one of k drawn samples is correct."""
    return 1 - math.comb(n - c, k) / math.comb(n, k)
