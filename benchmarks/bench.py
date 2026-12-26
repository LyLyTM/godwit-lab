"""Benchmark tables for godwit-lab. Run: python3 -m benchmarks.bench

All numbers exact (Fraction) unless printed as decimals for readability.
Base instance unless stated: W=(64,48,32,16), q=(1,3/4,1/2,1/4), kappa=1.
"""

from fractions import Fraction as F
import random

from godwit.core import (
    Instance, burn_immediately_schedule, clairvoyant_value, dp_value,
    eviction_value, horizon_extension, latest_burn_schedule,
    monotone_quality_vectors, never_burn, schedule_value,
    stochastic_dp_value,
)

W = (64, 48, 32, 16)
Q = (F(1), F(3, 4), F(1, 2), F(1, 4))
BASE = Instance(W, Q, 96, F(1), batch=1, prompt=16, horizon=48)


def dec(x):
    return "  n/a " if x is None else f"{float(x):7.3f}"


def t1_horizon_arithmetic():
    print("== 1. Horizon extension is pure arithmetic: dW/(batch*kappa) ==")
    print("batch  extension  max_horizon  eviction_budget_E")
    for batch in (1, 2, 4, 8, 16):
        inst = Instance(W, Q, 96, F(1, 4), batch=batch, prompt=16, horizon=1)
        print(f"{batch:5d}  {horizon_extension(inst):9d}  "
              f"{inst.max_horizon():11d}  {inst.eviction_budget():16d}")
    print("kappa=1/4, M=96, P=16. Extension halves as batch doubles,")
    print("until the prompt itself no longer fits beside the smallest level.")


def t2_latest_burn_optimal():
    print("\n== 2. No friction: latest-burn greedy == DP (census) ==")
    vecs = monotone_quality_vectors(4)
    eq = sum(1 for q in vecs
             if dp_value(Instance(W, q, 96, F(1), 1, 16, 48))[0]
             == schedule_value(Instance(W, q, 96, F(1), 1, 16, 48),
                               latest_burn_schedule(
                                   Instance(W, q, 96, F(1), 1, 16, 48))))
    print(f"quality vectors (monotone quarter grid, q0=1): {len(vecs)}")
    print(f"DP value == latest-burn value: {eq}/{len(vecs)}")
    print("Latest-burn is componentwise minimal among feasible schedules,")
    print("so with quality depending only on the current level the DP")
    print("schedule is forced: burn only when memory forces it.")
    v, s = dp_value(BASE)
    print(f"base: DP={v} schedule levels 0x17, 1x16, 2x15; "
          f"burn-immediately={schedule_value(BASE, burn_immediately_schedule(BASE))}, "
          f"never-burn completes {never_burn(BASE)[0]}/48 tokens")


def t3_foreign_cache():
    print("\n== 3. Foreign-cache penalty delta: burn early past a threshold ==")
    print("delta   DP value  start level  latest-burn value")
    latest = latest_burn_schedule(BASE)
    for delta in (F(0), F(1, 8), F(1, 4), F(17, 64), F(9, 32), F(3, 8), F(1, 2)):
        v, s = dp_value(BASE, delta=delta)
        print(f"{float(delta):.4f}  {dec(v)}  {s[0]:11d}  "
              f"{dec(schedule_value(BASE, latest, delta=delta))}")
    print("Exact threshold delta*=17/64: below it write the prompt with the")
    print("largest config and burn late; above it pre-burn one level so the")
    print("prompt cache is native. The abstract reports no detected accuracy")
    print("cost (delta~0), i.e. deep in the burn-late regime of this model.")


def t4_recopy():
    print("\n== 4. Recopy cost lambda per cached token at each switch ==")
    print("lambda   DP value  switches  levels used")
    for lam in (F(0), F(1, 64), F(1, 32), F(1, 16), F(4, 49), F(1, 8), F(1, 4)):
        v, s = dp_value(BASE, lam=lam)
        n = sum(1 for a, b in zip(s, s[1:]) if b > a)
        print(f"{float(lam):.4f}  {dec(v)}  {n:8d}  {sorted(set(s))}")
    print("Exact threshold lambda*=4/49: past it the optimal schedule skips")
    print("the middle level entirely (one big burn, one recopy).")


def t5_eviction_crossover():
    print("\n== 5. Burning vs eviction as prompt grows (M=80, E=16, T=24) ==")
    print("P   P/E  burn(DP)  evict g=1  evict g=2")
    for prompt in (8, 16, 24, 32, 40, 48):
        inst = Instance(W, Q, 80, F(1), 1, prompt, 24)
        v, _ = dp_value(inst)
        print(f"{prompt:3d}  {prompt/16:.2f}  {dec(v)}  "
              f"{dec(eviction_value(inst, 1))}  {dec(eviction_value(inst, 2))}")
    print("Burning wins through the middle ratios, then cannot complete at")
    print("all once prompt+horizon exceeds the smallest level's room;")
    print("eviction always completes, at degraded quality. The abstract's")
    print("'several times the eviction budget' regime needs the prompt to")
    print("still fit beside the burned weights.")


def t6_census_who_wins():
    print("\n== 6. Census: fraction of quality vectors where burning wins ==")
    vecs = monotone_quality_vectors(4)
    print("P   P/E  gamma=1   gamma=2   (of 35 monotone quarter vectors)")
    for prompt in (16, 24, 32, 40):
        row = []
        for gamma in (1, 2):
            wins = 0
            for q in vecs:
                inst = Instance(W, q, 80, F(1), 1, prompt, 24)
                v, _ = dp_value(inst)
                if v is not None and v > eviction_value(inst, gamma):
                    wins += 1
            row.append(wins)
        print(f"{prompt:3d}  {prompt/16:.2f}  {row[0]:4d}/35  {row[1]:4d}/35")
    print("Win rate peaks at intermediate P/E and falls as the prompt")
    print("approaches the burned model's room; steeper eviction decay")
    print("(gamma=2) widens the burning window.")


def t7_batch_window():
    print("\n== 7. Batch window (kappa=1/4, P=64, T=64, M=96) ==")
    print("batch  rho=B*k*P/dW  E   max_horizon  burn   evict g=1  evict g=2")
    for batch in (1, 2, 4, 8, 16, 32):
        inst = Instance(W, Q, 96, F(1, 4), batch, 64, 64)
        v, _ = dp_value(inst)
        rho = F(batch, 4) * 64 / 48
        print(f"{batch:5d}  {float(rho):12.3f}  {inst.eviction_budget():3d}  "
              f"{inst.max_horizon():11d}  {dec(v)}  "
              f"{dec(eviction_value(inst, 1))}  {dec(eviction_value(inst, 2))}")
    print("rho << 1: cache fits anyway, burning pointless. rho ~ 1: context")
    print("memory comparable to the burnable budget, burning matters.")
    print("rho >> 1: prompt alone busts even the burned model. This is the")
    print("abstract's batched-serving condition, as a window, not a monotone.")


def t8_fragmentation():
    print("\n== 8. Fragmentation eta: usable fraction of freed memory ==")
    print("eta   max_horizon  extension  completes T=48?")
    for eta in (F(1), F(3, 4), F(1, 2), F(1, 4)):
        inst = Instance(W, Q, 96, F(1), 1, 16, 48, eta=eta)
        print(f"{float(eta):.2f}  {inst.max_horizon():11d}  "
              f"{horizon_extension(inst):9d}  {inst.completable()}")
    print("Extension scales exactly with eta. At eta=1/2 the base horizon")
    print("is already uncompletable: the 'one allocation, no kept weight'")
    print("condition is load-bearing, not cosmetic.")


def t9_uncertainty():
    print("\n== 9. Uncertain horizon / prompt: irreversibility bites via delta ==")
    for delta in (F(0), F(1, 4), F(1, 2)):
        for horizons in ((24, 48), (16, 64)):
            probs = (F(1, 2), F(1, 2))
            stoch = stochastic_dp_value(BASE, horizons, probs, delta=delta)
            clair = clairvoyant_value(BASE, horizons, probs, delta=delta)
            print(f"delta={float(delta):.2f} T in {horizons}: "
                  f"adaptive={dec(stoch)} clairvoyant={dec(clair)} "
                  f"gap={dec(clair - stoch)}")
    print("Without friction the adaptive policy matches the clairvoyant")
    print("oracle exactly (burn-late needs no forecast). A foreign-cache")
    print("penalty creates a real forecasting gap.")
    print("Admission (prompt level chosen before P in {16,48} known, T=24):")
    def admission(pl, prompt):
        inst = Instance(W, Q, 96, F(1), 1, prompt, 24)
        if not inst.feasible(0, pl):
            return F(0)
        v, _ = dp_value(inst, prompt_level=pl)
        return v if v is not None else F(0)
    for pl in range(4):
        exp = sum(admission(pl, p) for p in (16, 48)) / 2
        print(f"  pre-burn to level {pl}: expected {dec(exp)}")
    oracle = sum(max(admission(pl, p) for pl in range(4)) for p in (16, 48)) / 2
    print(f"  oracle knowing P:    expected {dec(oracle)}")
    print("Pre-burning one level is the best hedge; level 0 fails admission")
    print("on the long prompt, deeper pre-burns waste quality on the short.")


def t10_levels_and_random():
    print("\n== 10. More nested levels: diminishing returns; random census ==")
    print("L   DP value  gain over L-1")
    prev = None
    for levels in range(2, 10):
        weights = tuple(round(64 - 48 * i / (levels - 1))
                        for i in range(levels))
        qualities = tuple(F(1) - F(3, 4) * F(i, levels - 1)
                          for i in range(levels))
        inst = Instance(weights, qualities, 96, F(1), 1, 16, 48)
        v, _ = dp_value(inst)
        gain = "" if prev is None else f"+{float(v - prev):.3f}"
        print(f"{levels}   {dec(v)}  {gain}")
        prev = v
    rng = random.Random(20261226)
    trials = wins = eq_latest = 0
    regret_imm = F(0)
    for _ in range(300):
        weights = tuple(sorted(rng.sample(range(8, 80), 4), reverse=True))
        qualities = tuple(sorted((F(rng.randrange(0, 9), 8)
                                  for _ in range(3)), reverse=True))
        qualities = (F(1),) + qualities
        inst = Instance(weights, qualities, rng.choice((80, 96, 112)),
                        F(1), 1, rng.choice((8, 16, 24, 32)),
                        rng.choice((24, 32, 48)))
        v, _ = dp_value(inst)
        if v is None:
            continue
        trials += 1
        if v == schedule_value(inst, latest_burn_schedule(inst)):
            eq_latest += 1
        bi = burn_immediately_schedule(inst)
        regret_imm += v - schedule_value(inst, bi)
        if v > eviction_value(inst, 1):
            wins += 1
    print(f"random completable instances: {trials}/300; "
          f"latest-burn == DP in {eq_latest}; "
          f"burning beats eviction(g=1) in {wins}; "
          f"mean burn-immediately regret {float(regret_imm / trials):.3f}")


if __name__ == "__main__":
    t1_horizon_arithmetic()
    t2_latest_burn_optimal()
    t3_foreign_cache()
    t4_recopy()
    t5_eviction_crossover()
    t6_census_who_wins()
    t7_batch_window()
    t8_fragmentation()
    t9_uncertainty()
    t10_levels_and_random()
