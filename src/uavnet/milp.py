"""MILP models solved with HiGHS (highspy).

Variables (in this order):
    x_j  in {0,1}       j in J        deploy a UAV at candidate site j
    z_p  in [0,1]       p=(i,j)       fraction of demand i served by UAV j
    f_a  >= 0           a=(u,v)       single-commodity flow on backhaul arc

Model P (connected, capacitated maximal covering):
    max  sum_p w_i z_p
    s.t. sum_{p: i} z_p <= 1                       (each demand once)
         z_p - x_j <= 0                            (only deployed UAVs serve)
         sum_{p: j} w_i z_p - C x_j <= 0           (UAV capacity)
         sum_j x_j <= K                            (budget)
         sum_{a=(g,v)} f_a - sum_j x_j = 0         (gateway supplies one unit per UAV)
         in_j(f) - out_j(f) - x_j = 0              (each UAV consumes one unit)
         f_(u,v) <= M_uv x_v, f_(u,v) <= M_uv x_u  (flow only between deployed UAVs)
Variants: connectivity=False drops the flow block (plain capacitated MCLP);
robust_degree=True adds  sum_{k in adj(j)} x_k + [j~g] >= 2 x_j.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

from .instance import Instance


def build_model(inst: Instance, connectivity=True, robust_degree=False,
                strong_link=True, K=None, neighbor_cut=True):
    K = inst.K if K is None else K
    nJ, nP = inst.nJ, len(inst.pair_i)
    nA = len(inst.arcs) if connectivity else 0
    nV = nJ + nP + nA
    ox, oz, of = 0, nJ, nJ + nP
    c = np.zeros(nV)
    c[oz:oz + nP] = -inst.w[inst.pair_i]

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0

    def add(cs, vs, l, u):
        nonlocal r
        rows.extend([r] * len(cs)); cols.extend(cs); vals.extend(vs)
        lo.append(l); hi.append(u); r += 1

    P = np.arange(nP)
    # (1) each demand at most once  -- vectorised
    A1 = sp.csr_matrix((np.ones(nP), (inst.pair_i, oz + P)), shape=(inst.nI, nV))
    # (2) z_p <= x_j (strong linking; implied for integer x by capacity)
    blocks = [A1]
    blo, bhi = [np.full(inst.nI, -np.inf)], [np.ones(inst.nI)]
    if strong_link:
        A2 = sp.csr_matrix((np.r_[np.ones(nP), -np.ones(nP)],
                            (np.r_[P, P], np.r_[oz + P, ox + inst.pair_j])),
                           shape=(nP, nV))
        blocks.append(A2); blo.append(np.full(nP, -np.inf)); bhi.append(np.zeros(nP))
    # (3) capacity (C = inf is encoded as the non-binding value sum(w))
    Ceff = min(inst.C, float(inst.w.sum()))
    A3 = sp.csr_matrix((np.r_[inst.w[inst.pair_i], -Ceff * np.ones(nJ)],
                        (np.r_[inst.pair_j, np.arange(nJ)],
                         np.r_[oz + P, ox + np.arange(nJ)])), shape=(nJ, nV))
    blocks.append(A3); blo.append(np.full(nJ, -np.inf)); bhi.append(np.zeros(nJ))
    # (4) budget
    add(list(range(nJ)), [1.0] * nJ, -np.inf, K)
    if connectivity:
        arcs = inst.arcs
        gw_arcs = np.where(arcs[:, 0] == -1)[0]
        add([of + a for a in gw_arcs] + list(range(nJ)),
            [1.0] * len(gw_arcs) + [-1.0] * nJ, 0.0, 0.0)
        # flow conservation per candidate
        inc = [[] for _ in range(nJ)]
        out = [[] for _ in range(nJ)]
        for a, (u, v) in enumerate(arcs):
            inc[v].append(a)
            if u >= 0:
                out[u].append(a)
        for j in range(nJ):
            add([of + a for a in inc[j]] + [of + a for a in out[j]] + [ox + j],
                [1.0] * len(inc[j]) + [-1.0] * len(out[j]) + [-1.0], 0.0, 0.0)
        # coupling f <= M x (M = K on gateway arcs, K-1 between UAVs)
        for a, (u, v) in enumerate(arcs):
            M = K if u < 0 else K - 1
            add([of + a, ox + v], [1.0, -M], -np.inf, 0.0)
            if u >= 0:
                add([of + a, ox + u], [1.0, -M], -np.inf, 0.0)
    if connectivity and neighbor_cut:
        # valid inequality: a deployed UAV not adjacent to the gateway needs a
        # deployed neighbour,  x_j <= sum_{k in adj(j)} x_k
        gw = set(inst.gw_adj.tolist())
        for j in range(nJ):
            if j not in gw:
                add(list(inst.adj[j]) + [j], [1.0] * len(inst.adj[j]) + [-1.0],
                    0.0, np.inf)
    if robust_degree:
        gw = set(inst.gw_adj.tolist())
        for j in range(nJ):
            # sum_k x_k - 2 x_j >= -[j adjacent to gateway]
            add(list(inst.adj[j]) + [j], [1.0] * len(inst.adj[j]) + [-2.0],
                -1.0 if j in gw else 0.0, np.inf)
    A4 = sp.csr_matrix((vals, (rows, cols)), shape=(r, nV))
    blocks.append(A4); blo.append(np.array(lo)); bhi.append(np.array(hi))
    A = sp.vstack(blocks, format="csr")
    lb, ub = np.zeros(nV), np.ones(nV)
    ub[of:] = np.inf
    integ = np.zeros(nV); integ[:nJ] = 1
    return dict(c=c, A=A, lo=np.concatenate(blo), hi=np.concatenate(bhi),
                lb=lb, ub=ub, integrality=integ, nJ=nJ, nP=nP, nA=nA)


def _warm_vector(inst: Instance, m, sites):
    """Complete feasible (x, z, f) for a connected site set: z from the exact
    capacitated assignment LP, f = subtree sizes on a BFS tree from g."""
    from collections import deque

    from scipy.optimize import linprog
    nJ, nP = m["nJ"], m["nP"]
    v = np.zeros(m["c"].size)
    sites = [int(s) for s in sites]
    v[sites] = 1.0
    Sset = set(sites)
    sel = np.where(np.isin(inst.pair_j, sites))[0]
    if len(sel):
        Ceff = min(inst.C, float(inst.w.sum()))
        pi, pj = inst.pair_i[sel], inst.pair_j[sel]
        jmap = {j: k for k, j in enumerate(sites)}
        A1 = sp.csr_matrix((np.ones(len(sel)), (pi, np.arange(len(sel)))), shape=(inst.nI, len(sel)))
        A2 = sp.csr_matrix((inst.w[pi], ([jmap[j] for j in pj], np.arange(len(sel)))),
                           shape=(len(sites), len(sel)))
        res = linprog(-inst.w[pi], A_ub=sp.vstack([A1, A2]),
                      b_ub=np.r_[np.ones(inst.nI), np.full(len(sites), Ceff)],
                      bounds=(0, 1), method="highs")
        v[nJ + sel] = np.clip(res.x, 0, 1)
    if m["nA"]:
        arc_id = {(int(u), int(w)): a for a, (u, w) in enumerate(inst.arcs)}
        parent, order = {}, []
        q = deque()
        for t in inst.gw_adj:
            if int(t) in Sset and int(t) not in parent:
                parent[int(t)] = -1; q.append(int(t))
        while q:
            u = q.popleft(); order.append(u)
            for t in inst.adj[u]:
                t = int(t)
                if t in Sset and t not in parent:
                    parent[t] = u; q.append(t)
        size = {u: 1 for u in order}
        for u in reversed(order):
            if parent[u] >= 0:
                size[parent[u]] += size[u]
        for u in order:
            v[nJ + nP + arc_id[(parent[u], u)]] = size[u]
    return v


def solve(inst: Instance, connectivity=True, robust_degree=False, relax=False,
          time_limit=600.0, mip_gap=1e-4, K=None, strong_link=True,
          neighbor_cut=True, warm_sites=None, verbose=False, seed=0):
    """Solve model (P) or a variant with HiGHS (highspy).

    warm_sites: optional connected placement (e.g. from SA) passed to HiGHS
    as the initial incumbent."""
    import highspy
    t0 = time.perf_counter()
    m = build_model(inst, connectivity, robust_degree, strong_link, K, neighbor_cut)
    A = m["A"].tocsc()
    inf = highspy.kHighsInf
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = A.shape[1], A.shape[0]
    lp.col_cost_ = m["c"]
    lp.col_lower_ = m["lb"]
    lp.col_upper_ = np.where(np.isinf(m["ub"]), inf, m["ub"])
    lp.row_lower_ = np.where(np.isinf(m["lo"]), -inf, m["lo"])
    lp.row_upper_ = np.where(np.isinf(m["hi"]), inf, m["hi"])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr
    lp.a_matrix_.index_ = A.indices
    lp.a_matrix_.value_ = A.data
    lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = A.shape[1], A.shape[0]
    if not relax:
        lp.integrality_ = [highspy.HighsVarType.kInteger if t else highspy.HighsVarType.kContinuous
                           for t in m["integrality"]]
    h = highspy.Highs()
    h.setOptionValue("output_flag", bool(verbose))
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", float(mip_gap))
    h.setOptionValue("random_seed", int(seed))
    h.passModel(lp)
    warm_obj = None
    if warm_sites is not None and not relax and len(warm_sites):
        sol = highspy.HighsSolution()
        wv = _warm_vector(inst, m, warm_sites)
        warm_obj = float(-(m["c"] @ wv))
        sol.col_value = list(wv)
        sol.value_valid = True
        h.setSolution(sol)
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    h.run()
    t_solve = time.perf_counter() - t0
    info = h.getInfo()
    status = h.getModelStatus()
    out = dict(status=h.modelStatusToString(status), t_build=t_build, t_solve=t_solve,
               n_vars=int(A.shape[1]), n_cons=int(A.shape[0]), connectivity=connectivity,
               robust=robust_degree, relax=relax, warm_obj=warm_obj)
    x_all = np.array(h.getSolution().col_value)
    if x_all.size == 0 or info.primal_solution_status == 0:
        out.update(obj=np.nan, bound=np.nan, gap=np.nan, sites=np.array([], int))
        return out
    x = x_all[:m["nJ"]]
    out["obj"] = -float(info.objective_function_value)
    out["x"] = x
    if relax:
        out.update(bound=out["obj"], gap=0.0, sites=np.where(x > 1e-6)[0])
    else:
        out["bound"] = -float(info.mip_dual_bound)
        out["gap"] = max(0.0, (out["bound"] - out["obj"]) / max(abs(out["obj"]), 1e-9))
        out["nodes"] = int(info.mip_node_count)
        out["sites"] = np.where(x > 0.5)[0]
    return out


def row_generation(inst: Instance, time_limit=600.0, mip_gap=1e-4):
    """Alternative exact method: solve the MCLP without the flow block and add
    node-separator cuts  x_j <= sum_{k in N(S)} x_k  for every UAV j in a
    component S that is not linked to the gateway, until the incumbent is
    connected. Returns the bound trajectory (one entry per round)."""
    from collections import deque

    import highspy  # noqa: F401  (same solver backend as solve())
    from scipy.optimize import Bounds, LinearConstraint, milp

    m = build_model(inst, connectivity=False)
    nV = m["c"].size
    gw = set(int(v) for v in inst.gw_adj)
    rows = []
    for j in range(inst.nJ):                        # singleton separators (= neighbour cut)
        if j not in gw:
            r = np.zeros(nV); r[inst.adj[j]] = 1; r[j] -= 1; rows.append(r)
    t0 = time.perf_counter()
    traj = []
    while True:
        R = sp.csr_matrix(np.array(rows))
        A = sp.vstack([m["A"], R])
        lo = np.r_[m["lo"], np.zeros(len(rows))]
        hi = np.r_[m["hi"], np.full(len(rows), np.inf)]
        left = time_limit - (time.perf_counter() - t0)
        if left <= 1:
            break
        res = milp(m["c"], constraints=LinearConstraint(A, lo, hi),
                   bounds=Bounds(m["lb"], m["ub"]), integrality=m["integrality"],
                   options=dict(time_limit=left, mip_rel_gap=mip_gap))
        if res.x is None:
            break
        S = [int(j) for j in np.where(res.x[:inst.nJ] > 0.5)[0]]
        traj.append(dict(t=time.perf_counter() - t0, bound=-float(res.fun), cuts=len(rows)))
        # components of the chosen UAVs
        Sset, seen, bad = set(S), set(), []
        for s0 in S:
            if s0 in seen:
                continue
            comp, q = [s0], deque([s0]); seen.add(s0)
            while q:
                u = q.popleft()
                for v in inst.adj[u]:
                    v = int(v)
                    if v in Sset and v not in seen:
                        seen.add(v); comp.append(v); q.append(v)
            if not set(comp) & gw:
                bad.append(comp)
        if not bad:
            return dict(sites=np.array(S), obj=-float(res.fun), traj=traj, solved=True,
                        t=time.perf_counter() - t0)
        for comp in bad:
            cs = set(comp)
            nb = set()
            for u in comp:
                nb.update(int(v) for v in inst.adj[u])
            nb -= cs
            for j in comp:
                r = np.zeros(nV); r[list(nb)] = 1; r[j] -= 1; rows.append(r)
    return dict(sites=np.array([], int), obj=np.nan, traj=traj, solved=False,
                t=time.perf_counter() - t0)
