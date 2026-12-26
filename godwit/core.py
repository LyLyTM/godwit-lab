"""Exact finite-control model of weight burning for KV cache (Godwit-style).

Self-formalised from the abstract of arXiv:2612.40182 (Jamali & Harris Jr,
"Godwit: Burning Model Weights for KV Cache During a Single Generation",
submitted 24 Dec 2026). Only the abstract was read; the paper's checkpoints,
DP formulation details and accuracy numbers are NOT reproduced. Everything
below is a small exact model of the mechanism the abstract describes:

- A model has nested sub-configurations (levels 0..L-1). Level 0 is the
  largest. Burning moves to a higher level index (smaller weights) and is
  irreversible within one generation.
- Memory constraint at generation step t (0-indexed):
      W[level] + batch * kappa * (prompt + t) <= M
  where kappa is the KV-cache cost of one token for one sequence.
- Each generated token earns quality q[level] (non-increasing in level).
- Optional frictions, each switchable and labelled as modelling choices:
  * foreign-cache penalty delta: if the current level is smaller than the
    level that wrote the prompt cache, every generated token loses delta
    quality (the abstract reports a distribution shift but no detected
    accuracy cost; delta > 0 tests how much cost would change the policy).
  * recopy cost lam: switching level at step t costs lam * (prompt + t),
    modelling a cache that cannot grow without recopying.
  * fragmentation eta: only a fraction eta of freed weight memory is
    usable by the cache (the abstract's "one allocation, no kept weight"
    condition, relaxed).
- Eviction baseline (never burn): the cache budget is
  E = floor((M - W[0]) / (batch*kappa)) tokens; when the needed context
  prompt + t exceeds E, per-token quality is q[0] * (E/(prompt+t))**gamma
  (gamma in {1, 2}), a self-defined retention model, not SnapKV/StreamingLLM.

All arithmetic is exact (fractions.Fraction). Standard library only.
"""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations_with_replacement

F = Fraction


class Instance:
    """One burning problem instance.

    weights: tuple of ints, strictly decreasing (level 0 largest).
    qualities: tuple of Fractions, non-increasing, same length.
    M: total device memory (int, same units as weights).
    kappa: Fraction, cache cost per token per sequence.
    batch: int >= 1. prompt: int >= 0. horizon: int >= 1 tokens to generate.
    eta: Fraction in (0, 1], usable fraction of freed memory.
    """

    def __init__(self, weights, qualities, M, kappa, batch=1, prompt=0,
                 horizon=1, eta=F(1)):
        assert len(weights) == len(qualities) >= 1
        assert all(weights[i] > weights[i + 1] for i in range(len(weights) - 1))
        assert all(qualities[i] >= qualities[i + 1]
                   for i in range(len(qualities) - 1))
        assert batch >= 1 and prompt >= 0 and horizon >= 1
        assert F(0) < eta <= F(1)
        self.W = tuple(weights)
        self.q = tuple(F(x) for x in qualities)
        self.M = M
        self.kappa = F(kappa)
        self.batch = batch
        self.P = prompt
        self.T = horizon
        self.eta = F(eta)
        self.L = len(weights)

    def eff_weight(self, level):
        """Weight footprint after fragmentation of the freed part."""
        return self.W[0] - self.eta * (self.W[0] - self.W[level])

    def cache_cost(self, t):
        return self.batch * self.kappa * (self.P + t)

    def feasible(self, t, level):
        return self.eff_weight(level) + self.cache_cost(t) <= self.M

    def min_level_at(self, t, floor=0):
        """Smallest level >= floor feasible at step t, or None."""
        for lv in range(floor, self.L):
            if self.feasible(t, lv):
                return lv
        return None

    def completable(self):
        """True iff some burn schedule finishes the whole horizon."""
        return self.min_level_at(self.T - 1) is not None

    def max_horizon(self):
        """Largest T (tokens generated) any schedule can complete."""
        # Need smallest level feasible at last step t = T-1.
        budget = self.M - self.eff_weight(self.L - 1)
        if budget < 0:
            return 0
        # batch*kappa*(P + T - 1) <= budget
        max_ctx = budget / (self.batch * self.kappa)  # Fraction
        t_max = int(max_ctx) - self.P  # largest feasible last step index
        return max(0, t_max + 1)

    def eviction_budget(self):
        """Cache tokens that fit beside the unburned weights."""
        budget = self.M - self.W[0]
        if budget < 0:
            return -1
        return int(F(budget) / (self.batch * self.kappa))


def token_quality(inst, level, prompt_level, delta):
    q = inst.q[level]
    if level > prompt_level:
        q -= delta
    return q


def dp_value(inst, delta=F(0), lam=F(0), prompt_level=None):
    """Optimal total quality over the horizon, exact DP.

    State (t, level): level used at step t-1 (floor for step t).
    prompt_level: level that wrote the prompt cache; if None the policy
    also chooses it (the level used at step 0 writes the prompt, so no
    foreign penalty until the first burn). Returns (value, schedule)
    where value is None if the horizon cannot be completed.
    """
    delta, lam = F(delta), F(lam)

    def solve(pl):
        @lru_cache(maxsize=None)
        def val(t, floor):
            if t == inst.T:
                return F(0)
            best = None
            for lv in range(floor, inst.L):
                if not inst.feasible(t, lv):
                    continue
                rest = val(t + 1, lv)
                if rest is None:
                    continue
                gain = token_quality(inst, lv, pl, delta)
                if t > 0 and lv > floor:
                    gain -= lam * (inst.P + t)
                total = gain + rest
                if best is None or total > best:
                    best = total
            return best

        v = val(0, pl)
        if v is None:
            return None, None
        # Reconstruct one optimal schedule (prefer staying / smaller level).
        sched, floor = [], pl
        for t in range(inst.T):
            for lv in range(floor, inst.L):
                if not inst.feasible(t, lv):
                    continue
                rest = val(t + 1, lv) if t + 1 < inst.T else F(0)
                if rest is None:
                    continue
                gain = token_quality(inst, lv, pl, delta)
                if t > 0 and lv > floor:
                    gain -= lam * (inst.P + t)
                if gain + rest == val(t, floor):
                    sched.append(lv)
                    floor = lv
                    break
        return v, tuple(sched)

    if prompt_level is not None:
        return solve(prompt_level)
    best_v, best_s = None, None
    for pl in range(inst.L):
        v, s = solve(pl)
        if v is not None and (best_v is None or v > best_v):
            best_v, best_s = v, s
    return best_v, best_s


def schedule_value(inst, schedule, delta=F(0), lam=F(0)):
    """Exact value of an explicit schedule; None if infeasible/non-monotone."""
    delta, lam = F(delta), F(lam)
    if len(schedule) != inst.T:
        return None
    total = F(0)
    pl = schedule[0]
    for t, lv in enumerate(schedule):
        if t > 0 and lv < schedule[t - 1]:
            return None
        if not inst.feasible(t, lv):
            return None
        total += token_quality(inst, lv, pl, delta)
        if t > 0 and lv > schedule[t - 1]:
            total -= lam * (inst.P + t)
    return total


def latest_burn_schedule(inst):
    """Greedy: smallest feasible level at each step (burn only when forced).

    Starts at level 0 if feasible, else the smallest feasible level.
    Returns None if the horizon cannot be completed.
    """
    sched, floor = [], 0
    for t in range(inst.T):
        lv = inst.min_level_at(t, floor)
        if lv is None:
            return None
        sched.append(lv)
        floor = lv
    return tuple(sched)


def burn_immediately_schedule(inst):
    """Smallest single level that fits the whole horizon, from step 0."""
    lv = inst.min_level_at(inst.T - 1)
    if lv is None or not inst.feasible(0, lv):
        return None
    return (lv,) * inst.T


def never_burn(inst):
    """(tokens_completed, total_quality) staying at level 0, no eviction."""
    done, total = 0, F(0)
    for t in range(inst.T):
        if not inst.feasible(t, 0):
            break
        done += 1
        total += inst.q[0]
    return done, total


def eviction_value(inst, gamma=1):
    """Never burn; evict to the cache budget E beside unburned weights.

    Per-token quality q[0] * min(1, (E/(P+t))**gamma). Returns None if the
    unburned weights alone exceed memory. Completes the horizon by
    construction (that is the point of eviction), at degraded quality.
    """
    E = inst.eviction_budget()
    if E < 0:
        return None
    total = F(0)
    for t in range(inst.T):
        ctx = inst.P + t
        if ctx <= E or ctx == 0:
            total += inst.q[0]
        else:
            total += inst.q[0] * F(E, ctx) ** gamma
    return total


def horizon_extension(inst):
    """Extra tokens completable by burning to the smallest level vs never.

    Exact: max_horizon minus tokens completable at level 0 alone.
    """
    budget0 = inst.M - inst.W[0]
    if budget0 < 0:
        never = 0
    else:
        never = max(0, int(F(budget0) / (inst.batch * inst.kappa)) - inst.P + 1)
    return inst.max_horizon() - never


def monotone_quality_vectors(levels=4, grid=(F(0), F(1, 4), F(1, 2), F(3, 4), F(1))):
    """All non-increasing quality vectors with q[0] = max(grid)."""
    top = max(grid)
    out = []
    for rest in combinations_with_replacement(grid, levels - 1):
        vec = (top,) + tuple(sorted(rest, reverse=True))
        out.append(vec)
    return out


def stochastic_dp_value(inst, horizons, probs, delta=F(0), lam=F(0)):
    """Optimal expected total quality when the horizon is uncertain.

    horizons: tuple of possible T values; probs: Fractions summing to 1.
    The policy adapts as generation proceeds (it learns T only by the
    generation ending). Schedules that cannot complete a realised horizon
    earn only the tokens generated before memory runs out in that scenario
    (truncation), matching never_burn semantics. The prompt level is the
    level used at step 0.
    """
    delta, lam = F(delta), F(lam)
    t_max = max(horizons)
    survival = [sum(p for h, p in zip(horizons, probs) if h > t)
                for t in range(t_max)]

    def solve(pl):
        @lru_cache(maxsize=None)
        def val(t, floor):
            if t >= t_max or survival[t] == 0:
                return F(0)
            best = None
            for lv in range(floor, inst.L):
                if not inst.feasible(t, lv):
                    continue
                gain = survival[t] * token_quality(inst, lv, pl, delta)
                if t > 0 and lv > floor:
                    gain -= survival[t] * lam * (inst.P + t)
                total = gain + val(t + 1, lv)
                if best is None or total > best:
                    best = total
            # If nothing is feasible, generation truncates: value 0 more.
            return best if best is not None else F(0)

        return val(0, pl)

    return max(solve(pl) for pl in range(inst.L))


def clairvoyant_value(inst, horizons, probs, delta=F(0), lam=F(0)):
    """Expected value when the horizon is known in advance (oracle).

    Per scenario: DP value if completable, else best truncated value
    (optimal schedule for the completable prefix). Exact.
    """
    total = F(0)
    for h, p in zip(horizons, probs):
        sub = Instance(inst.W, inst.q, inst.M, inst.kappa, inst.batch,
                       inst.P, h, inst.eta)
        v, _ = dp_value(sub, delta, lam)
        if v is None:
            mh = sub.max_horizon()
            if mh == 0:
                v = F(0)
            else:
                sub2 = Instance(inst.W, inst.q, inst.M, inst.kappa,
                                inst.batch, inst.P, mh, inst.eta)
                v, _ = dp_value(sub2, delta, lam)
        total += p * v
    return total
