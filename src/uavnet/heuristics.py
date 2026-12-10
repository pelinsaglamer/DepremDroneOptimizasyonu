"""Baselines and heuristics.

M0  naive_kmeans      : weighted k-means centres snapped to sites (no backhaul)
M4  connected_greedy  : ratio greedy that grows a tree from the gateway, adding
                        at each step the shortest relay path whose (marginal
                        served population)/(#new UAVs) is largest
M5  simulated_annealing: local search over connected sets, started from M4
A fast surrogate (sequential capacitated filling) scores candidate moves;
every reported number is recomputed with the exact evaluator.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

from .evaluate import connected_component, served_population
from .instance import Instance


# ---------------------------------------------------------------- surrogate
def fill(inst: Instance, sites, residual=None):
    """Sequential capacitated filling: each UAV takes up to C of the
    still-unserved demand in its disk. Lower bound on the exact LP value."""
    r = inst.w.copy() if residual is None else residual.copy()
    total = 0.0
    for j in sites:
        idx = inst.cover_of[j]
        avail = r[idx].sum()
        if avail <= 0:
            continue
        take = min(inst.C, avail)
        r[idx] *= (1 - take / avail)
        total += take
    return total, r


def surrogate(inst, sites):
    return fill(inst, sites)[0]


# ---------------------------------------------------------------- M0
def naive_kmeans(inst: Instance, K=None, seed=0):
    K = inst.K if K is None else K
    km = KMeans(n_clusters=K, n_init=10, random_state=seed)
    km.fit(inst.demand_xy, sample_weight=inst.w)
    tree = cKDTree(inst.cand_xy)
    chosen = []
    for c in km.cluster_centers_:
        _, order = tree.query(c, k=min(20, inst.nJ))
        for j in np.atleast_1d(order):
            if j not in chosen:
                chosen.append(int(j)); break
    return np.array(chosen, dtype=int)


def mclp_greedy(inst: Instance, K=None):
    """Greedy capacitated max-cover ignoring backhaul (unconnected baseline)."""
    K = inst.K if K is None else K
    r = inst.w.copy(); chosen = []
    for _ in range(K):
        gains = np.array([min(inst.C, r[inst.cover_of[j]].sum()) for j in range(inst.nJ)])
        gains[chosen] = -1
        j = int(np.argmax(gains)); chosen.append(j)
        _, r = fill(inst, [j], r)
    return np.array(chosen, dtype=int)


# ---------------------------------------------------------------- M4
def _bfs_from_tree(inst: Instance, tree_nodes, gateway_in=True):
    """Hop distance & parent from the current tree to every site."""
    dist = np.full(inst.nJ, np.inf); par = np.full(inst.nJ, -2, dtype=int)
    q = deque()
    for t in tree_nodes:
        dist[t] = 0; par[t] = -3; q.append(t)
    if gateway_in:
        for v in inst.gw_adj:
            if dist[v] == np.inf:
                dist[v] = 1; par[v] = -1; q.append(v)
    while q:
        u = q.popleft()
        for v in inst.adj[u]:
            if dist[v] == np.inf:
                dist[v] = dist[u] + 1; par[v] = u; q.append(v)
    return dist, par


def connected_greedy(inst: Instance, K=None):
    K = inst.K if K is None else K
    S, r = [], inst.w.copy()
    while len(S) < K:
        dist, par = _bfs_from_tree(inst, S)
        budget = K - len(S)
        best, best_ratio = None, -1.0
        for j in range(inst.nJ):
            d = dist[j]
            if d == 0 or d == np.inf or d > budget:
                continue
            path, v = [], j
            while v >= 0 and dist[v] > 0:
                path.append(v); v = par[v]
            gain, _ = fill(inst, path[::-1], r)
            ratio = gain / len(path)
            if ratio > best_ratio + 1e-9:
                best, best_ratio = path[::-1], ratio
        if best is None or best_ratio <= 0:
            break
        _, r = fill(inst, best, r)
        S.extend(best)
    return np.array(S, dtype=int)


# ---------------------------------------------------------------- M5
def _is_connected(inst, S):
    return len(connected_component(inst, S)) == len(S)


def simulated_annealing(inst: Instance, init=None, K=None, iters=4000, T0=None,
                        alpha=None, seed=0):
    K = inst.K if K is None else K
    rng = np.random.default_rng(seed)
    S = list(connected_greedy(inst, K) if init is None else init)
    cur = surrogate(inst, S)
    best_S, best = list(S), cur
    T0 = 0.02 * inst.w.sum() / max(K, 1) if T0 is None else T0
    alpha = (1e-3) ** (1 / iters) if alpha is None else alpha
    T = T0
    for _ in range(iters):
        Sset = set(S)
        move = rng.random()
        cand = None
        if move < 0.6 and S:          # relocate: drop one, add one on the frontier
            out = S[rng.integers(len(S))]
            rest = [s for s in S if s != out]
            front = set(int(v) for v in inst.gw_adj)
            for u in rest:
                front.update(int(v) for v in inst.adj[u])
            front -= set(rest); front.discard(out)
            if front:
                cand = rest + [int(rng.choice(sorted(front)))]
        elif move < 0.8 and len(S) < K:  # add on frontier
            front = set(int(v) for v in inst.gw_adj)
            for u in S:
                front.update(int(v) for v in inst.adj[u])
            front -= Sset
            if front:
                cand = S + [int(rng.choice(sorted(front)))]
        elif S:                          # shift one UAV to a neighbouring site
            k = rng.integers(len(S)); u = S[k]
            nb = [int(v) for v in inst.adj[u] if v not in Sset]
            if nb:
                cand = list(S); cand[k] = nb[rng.integers(len(nb))]
        if cand is None or not _is_connected(inst, cand):
            T *= alpha; continue
        val = surrogate(inst, cand)
        if val >= cur or rng.random() < math.exp((val - cur) / max(T, 1e-9)):
            S, cur = cand, val
            if cur > best:
                best, best_S = cur, list(S)
        T *= alpha
    return np.array(best_S, dtype=int)
