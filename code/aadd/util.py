"""Formatting helpers. Numbers in the paper are rounded half-up (decimal), not by Python's float formatting."""
from decimal import Decimal, ROUND_HALF_UP


def rnd(x, n):
    q = Decimal(1).scaleb(-n) if n > 0 else Decimal(1)
    return str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))
