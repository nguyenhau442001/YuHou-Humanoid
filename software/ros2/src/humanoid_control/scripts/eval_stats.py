#!/usr/bin/env python3
"""Statistics of the fall-rate gates: how many episodes a claim needs, when a test may stop, and whether one policy
falls less than another. Episodes are Bernoulli trials (fall or not), independent across seeds.

  Clopper-Pearson (1934) exact one-sided upper bound on the fall rate after k falls in n episodes.
  n_demo: the fewest episodes that show p <= p_max at confidence conf when at most k falls occur (k = 0: the
          "rule of three", n ~ 3 / p_max at 95 %).
  oc: operating characteristic, P(a gate "<= kmax falls in n" passes) for a true rate p (acceptance sampling).
  Sprt: Wald's (1945) sequential probability ratio test of p <= p0 against p >= p1, error rates alpha and beta.
  mcnemar: exact McNemar (1947) test on paired episodes (same seed, same disturbances: common random numbers),
           the binomial test of the discordant pairs b (A fell, B did not) against c (B fell, A did not).
  mcnemar_n: paired episodes for power 1 - beta at two-sided level alpha (Connor 1987).

    python3 eval_stats.py                  # the tables for the YuHou gates
"""
import math

import numpy as np
from scipy import stats


def cp_upper(k, n, conf=0.95):
    """One-sided Clopper-Pearson upper bound on p after k events in n trials."""
    return 1.0 if k >= n else float(stats.beta.ppf(conf, k + 1, n - k))


def n_demo(p_max, conf=0.95, k=0):
    """Fewest trials whose Clopper-Pearson upper bound with k events is at most p_max."""
    lo, hi = k + 1, int(50 * (k + 3) / p_max)
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if cp_upper(k, mid, conf) <= p_max else (mid + 1, hi)
    return lo


def oc(p, n, kmax=0):
    """P(at most kmax events in n trials) at true rate p."""
    return float(stats.binom.cdf(kmax, n, p))


class Sprt:
    """Wald SPRT, H0: p = p0 (accept: safe) against H1: p = p1 > p0 (reject), with a truncation n_max at which the
    test decides H1 unless the bound shows p <= p1 (Clopper-Pearson at 1 - alpha)."""

    def __init__(self, p0, p1, alpha=0.05, beta=0.05, n_max=None):
        self.p0, self.p1, self.alpha, self.n_max = p0, p1, alpha, n_max
        self.a, self.b = math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha)
        self.s1, self.s0 = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))     # per event, per non-event

    def llr(self, k, n):
        return k * self.s1 + (n - k) * self.s0

    def decide(self, k, n):
        """'safe', 'unsafe' or 'continue' after k events in n trials."""
        r = self.llr(k, n)
        if r <= self.a:
            return "safe"
        if r >= self.b:
            return "unsafe"
        if self.n_max and n >= self.n_max:
            return "safe" if cp_upper(k, n, 1 - self.alpha) <= self.p1 else "unsafe"
        return "continue"

    def n_safe(self, k):
        """Trials after which k events (none more) accept H0."""
        return math.ceil((self.a - k * self.s1) / self.s0)

    def k_unsafe(self, n):
        """Events within n trials that reject H0."""
        return math.ceil((self.b - n * self.s0) / (self.s1 - self.s0))

    def simulate(self, p, runs=20000, seed=0):
        """(P(decide safe), mean trials, 95th-percentile trials) at true rate p, by Monte Carlo."""
        rng, cap = np.random.default_rng(seed), self.n_max or 100000
        safe, ns = 0, []
        for _ in range(runs):
            x = np.cumsum(rng.random(cap) < p)
            r = x * self.s1 + (np.arange(1, cap + 1) - x) * self.s0
            hit = np.flatnonzero((r <= self.a) | (r >= self.b))
            n = int(hit[0]) + 1 if len(hit) else cap
            safe += self.decide(int(x[n - 1]), n) == "safe"
            ns.append(n)
        return safe / runs, float(np.mean(ns)), float(np.percentile(ns, 95))


def mcnemar(b, c):
    """Exact two-sided p-value that A and B fall at the same rate, from the discordant pairs b and c."""
    return 1.0 if b + c == 0 else float(min(1.0, 2 * stats.binom.cdf(min(b, c), b + c, 0.5)))


def mcnemar_n(p_a, p_b, p_disc, alpha=0.05, beta=0.2):
    """Paired trials for McNemar at power 1 - beta: p_a, p_b the two fall rates, p_disc the discordant share
    (>= |p_a - p_b|; = p_a + p_b - 2 p_both)."""
    d, za, zb = p_a - p_b, stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(1 - beta)
    return math.ceil((za * math.sqrt(p_disc) + zb * math.sqrt(p_disc - d * d)) ** 2 / (d * d))


def two_sample_n(p_a, p_b, alpha=0.05, beta=0.2):
    """Trials per arm to tell two independent fall rates apart (normal approximation, pooled)."""
    za, zb, pm = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(1 - beta), (p_a + p_b) / 2
    return math.ceil((za * math.sqrt(2 * pm * (1 - pm)) + zb * math.sqrt(p_a * (1 - p_a) + p_b * (1 - p_b))) ** 2
                     / (p_a - p_b) ** 2)


def main():
    print("Episodes to show a fall rate <= p_max at 95 % (Clopper-Pearson), with at most k falls:")
    for p_max in (0.05, 0.01, 0.005, 0.001):
        print(f"  p_max {p_max:<6}", "  ".join(f"k={k}: {n_demo(p_max, 0.95, k)}" for k in (0, 1, 2, 3, 5)))
    print(f"95 % upper bound after 0 falls: n=10 {cp_upper(0, 10):.3f}, n=100 {cp_upper(0, 100):.3f}, "
          f"n=900 {cp_upper(0, 900):.4f}; 4 in 900: {cp_upper(4, 900):.4f}")
    print("P(pass) of '0 falls in n' gates at true rate p (oc):")
    for n in (100, 1000):
        print(f"  n={n:<5}", "  ".join(f"p={p}: {oc(p, n):.3f}" for p in (0.001, 0.004, 0.01, 0.03)))
    t = Sprt(0.003, 0.01, 0.05, 0.05, n_max=3000)
    print(f"SPRT p0=0.003 p1=0.01 a=b=0.05: accept safe at 0 falls after {t.n_safe(0)}, 1 after {t.n_safe(1)}, "
          f"2 after {t.n_safe(2)}, 3 after {t.n_safe(3)}; reject at {t.k_unsafe(100)} falls in 100, "
          f"{t.k_unsafe(500)} in 500")
    for p in (0.001, 0.003, 0.005, 0.01, 0.02):
        s, m, q = t.simulate(p, 4000)
        print(f"  true p={p}: P(safe) {s:.3f}, mean episodes {m:.0f}, 95th pct {q:.0f}")
    print("Telling 1.0 % from 0.4 % falls at power 0.8, alpha 0.05: independent "
          f"{two_sample_n(0.01, 0.004)} per arm; paired (CRN) with shared falls 0.2 %: "
          f"{mcnemar_n(0.01, 0.004, 0.01 + 0.004 - 2 * 0.002)}, 0.3 %: {mcnemar_n(0.01, 0.004, 0.008)}")


if __name__ == "__main__":
    main()
