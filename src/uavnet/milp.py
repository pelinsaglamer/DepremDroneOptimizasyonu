"""MILP models solved with HiGHS (through scipy.optimize.milp).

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
from scipy.optimize import Bounds, LinearConstraint, milp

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


def solve(inst: Instance, connectivity=True, robust_degree=False, relax=False,
          time_limit=600.0, mip_gap=1e-4, K=None, strong_link=True,
          neighbor_cut=True, verbose=False):
    t0 = time.perf_counter()
    m = build_model(inst, connectivity, robust_degree, strong_link, K, neighbor_cut)
    t_build = time.perf_counter() - t0
    integ = np.zeros_like(m["integrality"]) if relax else m["integrality"]
    t0 = time.perf_counter()
    res = milp(m["c"], constraints=LinearConstraint(m["A"], m["lo"], m["hi"]),
               bounds=Bounds(m["lb"], m["ub"]), integrality=integ,
               options=dict(time_limit=time_limit, mip_rel_gap=mip_gap, disp=verbose))
    t_solve = time.perf_counter() - t0
    out = dict(status=res.status, message=res.message, t_build=t_build,
               t_solve=t_solve, n_vars=m["c"].size, n_cons=m["A"].shape[0],
               connectivity=connectivity, robust=robust_degree, relax=relax)
    if res.x is None:
        out.update(obj=np.nan, bound=np.nan, gap=np.nan, sites=np.array([], int))
        return out
    x = res.x[:m["nJ"]]
    out["obj"] = -res.fun
    out["x"] = x
    if relax:
        out["bound"] = -res.fun
        out["gap"] = 0.0
        out["sites"] = np.where(x > 1e-6)[0]
    else:
        out["bound"] = -getattr(res, "mip_dual_bound", res.fun)
        out["gap"] = float(getattr(res, "mip_gap", 0.0))
        out["nodes"] = int(getattr(res, "mip_node_count", 0))
        out["sites"] = np.where(x > 0.5)[0]
    return out
