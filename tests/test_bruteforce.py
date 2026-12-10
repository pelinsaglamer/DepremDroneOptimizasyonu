"""Correctness: on tiny instances the MILP optimum must equal exhaustive search
over all connected site sets of size <= K (evaluated by the independent LP)."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uavnet.data import synthetic_demand  # noqa: E402
from uavnet.evaluate import connected_component, served_population  # noqa: E402
from uavnet.heuristics import connected_greedy, simulated_annealing  # noqa: E402
from uavnet.instance import build_instance  # noqa: E402
from uavnet.milp import solve  # noqa: E402


def tiny(seed, K=3, C=25_000.0):
    xy, w, m = synthetic_demand(60, width=1500, height=1500, n_clusters=3,
                                total_pop=60_000, seed=seed)
    return build_instance(xy, w, m, spacing=375, gateway_xy=(0, 0), r_c=380,
                          R_b=560, K=K, C=C)


def brute(inst):
    best = 0.0
    for k in range(1, inst.K + 1):
        for S in itertools.combinations(range(inst.nJ), k):
            if len(connected_component(inst, S)) == k:
                best = max(best, served_population(inst, S))
    return best


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("C", [12_000.0, float("inf")])
def test_milp_matches_bruteforce(seed, C):
    inst = tiny(seed, C=C)
    assert inst.nJ <= 16
    r = solve(inst, time_limit=60, mip_gap=0)
    opt = brute(inst)
    assert r["obj"] == pytest.approx(opt, rel=1e-6, abs=1e-3)
    # the reported sites must be connected and achieve the objective
    assert len(connected_component(inst, r["sites"])) == len(r["sites"])
    assert served_population(inst, r["sites"]) == pytest.approx(opt, rel=1e-6)
    # heuristics are feasible and never exceed the optimum
    for S in (connected_greedy(inst), simulated_annealing(inst, iters=500)):
        assert len(S) <= inst.K
        assert len(connected_component(inst, S)) == len(S)
        assert served_population(inst, S) <= opt + 1e-6


def test_lp_relaxation_is_upper_bound():
    inst = tiny(0)
    assert solve(inst, relax=True)["obj"] >= solve(inst)["obj"] - 1e-6
