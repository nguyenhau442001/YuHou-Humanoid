"""eval_stats: the exact bounds, sample sizes, SPRT and McNemar against known values."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import eval_stats as S  # noqa: E402


def test_clopper_pearson_rule_of_three():
    assert S.cp_upper(0, 100) == pytest.approx(1 - 0.05 ** (1 / 100))      # 0 events: 1 - alpha^(1/n)
    assert S.n_demo(0.01) == 299                                           # ~3 / p
    assert S.cp_upper(1, S.n_demo(0.01, k=1)) <= 0.01 < S.cp_upper(1, S.n_demo(0.01, k=1) - 1)


def test_sprt_boundaries():
    t = S.Sprt(0.003, 0.01)
    n = t.n_safe(0)
    assert t.decide(0, n) == "safe" and t.decide(0, n - 1) == "continue"
    assert t.decide(t.k_unsafe(100), 100) == "unsafe" and t.decide(t.k_unsafe(100) - 1, 100) != "unsafe"


def test_mcnemar_exact():
    assert S.mcnemar(0, 5) == pytest.approx(2 / 32)
    assert S.mcnemar(3, 3) == 1.0 and S.mcnemar(0, 0) == 1.0


def test_pairing_needs_fewer_episodes():
    assert S.mcnemar_n(0.01, 0.004, 0.01) < S.two_sample_n(0.01, 0.004)
