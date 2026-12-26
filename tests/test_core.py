import unittest
from fractions import Fraction as F

from godwit.core import (
    Instance, burn_immediately_schedule, clairvoyant_value, dp_value,
    eviction_value, horizon_extension, latest_burn_schedule,
    monotone_quality_vectors, never_burn, schedule_value,
    stochastic_dp_value,
)

W = (64, 48, 32, 16)
Q = (F(1), F(3, 4), F(1, 2), F(1, 4))
BASE = Instance(W, Q, 96, F(1), batch=1, prompt=16, horizon=48)


class TestArithmetic(unittest.TestCase):
    def test_horizon_extension_exact(self):
        # Burnable budget 48, kappa=1, batch=1: exactly 48 extra tokens.
        self.assertEqual(horizon_extension(BASE), 48)
        self.assertEqual(BASE.max_horizon(), 65)
        self.assertEqual(BASE.eviction_budget(), 32)

    def test_extension_scales_inverse_batch(self):
        for batch, ext in [(1, 48), (2, 24), (4, 12)]:
            inst = Instance(W, Q, 96, F(1), batch=batch, prompt=0, horizon=1)
            self.assertEqual(horizon_extension(inst), ext)

    def test_fragmentation_scales_extension(self):
        for eta, ext in [(F(1), 48), (F(3, 4), 36), (F(1, 2), 24), (F(1, 4), 12)]:
            inst = Instance(W, Q, 96, F(1), batch=1, prompt=16, horizon=48,
                            eta=eta)
            self.assertEqual(horizon_extension(inst), ext)

    def test_prompt_alone_can_block_burning(self):
        # Prompt cache 48 beside smallest weights 16 exceeds M=80 at T=24
        # end (ctx 71); eviction still completes by construction.
        inst = Instance(W, Q, 80, F(1), batch=1, prompt=48, horizon=24)
        self.assertFalse(inst.completable())
        self.assertIsNone(dp_value(inst)[0])
        self.assertIsNotNone(eviction_value(inst, 1))


class TestPolicies(unittest.TestCase):
    def test_latest_burn_is_optimal_without_friction_census(self):
        vecs = monotone_quality_vectors(4)
        self.assertEqual(len(vecs), 35)
        for q in vecs:
            inst = Instance(W, q, 96, F(1), batch=1, prompt=16, horizon=48)
            v, _ = dp_value(inst)
            self.assertEqual(v, schedule_value(inst, latest_burn_schedule(inst)))

    def test_latest_burn_pointwise_minimal(self):
        latest = latest_burn_schedule(BASE)
        self.assertEqual(latest[0], 0)
        self.assertEqual(latest[16], 0)
        self.assertEqual(latest[17], 1)
        self.assertEqual(latest[32], 1)
        self.assertEqual(latest[33], 2)
        v, sched = dp_value(BASE)
        self.assertEqual(v, F(73, 2))
        self.assertEqual(sched, latest)

    def test_burn_immediately_and_never(self):
        bi = burn_immediately_schedule(BASE)
        self.assertEqual(bi, (2,) * 48)
        self.assertEqual(schedule_value(BASE, bi), F(24))
        self.assertEqual(never_burn(BASE), (17, F(17)))

    def test_schedule_value_rejects_infeasible_and_nonmonotone(self):
        self.assertIsNone(schedule_value(BASE, (0,) * 48))
        bad = list(latest_burn_schedule(BASE))
        bad[20] = 0  # un-burn
        self.assertIsNone(schedule_value(BASE, tuple(bad)))


class TestFrictions(unittest.TestCase):
    def test_foreign_cache_threshold_exact(self):
        # Start-at-0 value 73/2 - 31*delta; start-at-1 value 129/4 - 15*delta.
        # Equal at delta = 17/64.
        for delta, start in [(F(1, 4), 0), (F(17, 64), 0), (F(9, 32), 1),
                             (F(1, 2), 1)]:
            _, sched = dp_value(BASE, delta=delta)
            self.assertEqual(sched[0], start, f"delta={delta}")
        v, _ = dp_value(BASE, delta=F(17, 64))
        self.assertEqual(v, F(73, 2) - 31 * F(17, 64))
        # Latest-burn (start 0) is strictly worse past the threshold.
        latest = latest_burn_schedule(BASE)
        self.assertLess(schedule_value(BASE, latest, delta=F(1, 2)),
                        dp_value(BASE, delta=F(1, 2))[0])

    def test_recopy_threshold_exact(self):
        # Two switches: 73/2 - 82*lam; skip level 1: 65/2 - 33*lam.
        # Equal at lam = 4/49.
        for lam, switches in [(F(1, 16), 2), (F(4, 49), 2), (F(1, 8), 1),
                              (F(1, 4), 1)]:
            _, sched = dp_value(BASE, lam=lam)
            n = sum(1 for a, b in zip(sched, sched[1:]) if b > a)
            self.assertEqual(n, switches, f"lam={lam}")
        v, _ = dp_value(BASE, lam=F(4, 49))
        self.assertEqual(v, F(73, 2) - 82 * F(4, 49))


class TestEviction(unittest.TestCase):
    def test_eviction_no_degradation_when_fits(self):
        inst = Instance(W, Q, 96, F(1), batch=1, prompt=8, horizon=16)
        self.assertEqual(eviction_value(inst, 1), F(16))

    def test_burning_wins_census_counts(self):
        vecs = monotone_quality_vectors(4)
        for prompt, gamma, wins in [(16, 1, 22), (24, 1, 24), (32, 1, 19),
                                    (40, 1, 17), (24, 2, 32)]:
            n = 0
            for q in vecs:
                inst = Instance(W, q, 80, F(1), batch=1, prompt=prompt,
                                horizon=24)
                v, _ = dp_value(inst)
                if v is not None and v > eviction_value(inst, gamma):
                    n += 1
            self.assertEqual(n, wins, f"P={prompt} gamma={gamma}")


class TestUncertainty(unittest.TestCase):
    def test_stochastic_equals_clairvoyant_without_friction(self):
        for horizons in [(24, 48), (16, 64)]:
            probs = (F(1, 2), F(1, 2))
            self.assertEqual(stochastic_dp_value(BASE, horizons, probs),
                             clairvoyant_value(BASE, horizons, probs))

    def test_foreign_penalty_creates_clairvoyant_gap(self):
        horizons, probs = (16, 64), (F(1, 2), F(1, 2))
        stoch = stochastic_dp_value(BASE, horizons, probs, delta=F(1, 2))
        clair = clairvoyant_value(BASE, horizons, probs, delta=F(1, 2))
        self.assertEqual(stoch, F(133, 8))
        self.assertEqual(clair, F(37, 2))
        self.assertLess(stoch, clair)

    def test_admission_regret(self):
        # Prompt length unknown in {16, 48}, T=24: prompt level must be
        # chosen before P is known; infeasible prompt earns 0.
        def admission(pl, prompt):
            inst = Instance(W, Q, 96, F(1), batch=1, prompt=prompt,
                            horizon=24)
            if not inst.feasible(0, pl):
                return F(0)
            v, _ = dp_value(inst, prompt_level=pl)
            return v if v is not None else F(0)

        expected = [sum(admission(pl, p) for p in (16, 48)) / 2
                    for pl in range(4)]
        self.assertEqual(expected, [F(89, 8), F(57, 4), F(89, 8), F(6)])
        oracle = sum(max(admission(pl, p) for pl in range(4))
                     for p in (16, 48)) / 2
        self.assertEqual(oracle, F(131, 8))
        self.assertLess(max(expected), oracle)


if __name__ == "__main__":
    unittest.main()
