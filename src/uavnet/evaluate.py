"""Independent evaluator: given a set of deployed sites it checks backhaul
connectivity to the gateway (BFS) and computes the *served* population with an
exact capacitated assignment LP (HiGHS via scipy.optimize.linprog)."""
from __future__ import annotations

from collections import deque

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from .instance import Instance


def connected_component(inst: Instance, sites):
    """Sites reachable from the gateway through deployed UAVs only."""
    S = set(int(s) for s in sites)
    seen = set(int(v) for v in inst.gw_adj if int(v) in S)
    q = deque(seen)
    while q:
        u = q.popleft()
        for v in inst.adj[u]:
            v = int(v)
            if v in S and v not in seen:
                seen.add(v); q.append(v)
    return np.array(sorted(seen), dtype=int)


def served_population(inst: Instance, sites):
    """max sum w_i z_ij s.t. sum_j z_ij <= 1, sum_i w_i z_ij <= C, j in sites."""
    sites = np.asarray(sites, dtype=int)
    if len(sites) == 0:
        return 0.0
    I, J = [], []
    for k, j in enumerate(sites):
        I.append(inst.cover_of[j]); J.append(np.full(len(inst.cover_of[j]), k))
    I = np.concatenate(I); J = np.concatenate(J)
    n = len(I)
    if n == 0:
        return 0.0
    w = inst.w[I]
    if np.isinf(inst.C):
        return float(inst.w[np.unique(I)].sum())
    A1 = sp.csr_matrix((np.ones(n), (I, np.arange(n))), shape=(inst.nI, n))
    A2 = sp.csr_matrix((w, (J, np.arange(n))), shape=(len(sites), n))
    A = sp.vstack([A1, A2], format="csr")
    b = np.r_[np.ones(inst.nI), np.full(len(sites), inst.C)]
    res = linprog(-w, A_ub=A, b_ub=b, bounds=(0, 1), method="highs")
    return float(-res.fun)


def evaluate(inst: Instance, sites):
    sites = np.unique(np.asarray(sites, dtype=int))
    comp = connected_component(inst, sites)
    pop = float(inst.w.sum())
    nominal = served_population(inst, sites)
    connected = served_population(inst, comp)
    return dict(n_uav=int(len(sites)), n_connected=int(len(comp)),
                nominal=nominal, connected=connected,
                nominal_pct=100 * nominal / pop, connected_pct=100 * connected / pop)


def single_failure(inst: Instance, sites):
    """Coverage after each single UAV failure (exhaustive, not sampled).

    Returns (expected served, worst-case served) over the |S| equally likely
    failures, measuring only UAVs still connected to the gateway."""
    sites = np.unique(np.asarray(sites, dtype=int))
    vals = []
    for s in sites:
        rest = sites[sites != s]
        vals.append(served_population(inst, connected_component(inst, rest)))
    vals = np.array(vals) if vals else np.array([0.0])
    return float(vals.mean()), float(vals.min())
