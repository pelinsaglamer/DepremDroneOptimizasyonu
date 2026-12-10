"""Problem instance: demand points, candidate UAV sites, gateway, and the
coverage / backhaul graphs derived from geometry."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Instance:
    demand_xy: np.ndarray          # (nI, 2) metres
    w: np.ndarray                  # (nI,) people
    cand_xy: np.ndarray            # (nJ, 2)
    gateway_xy: np.ndarray         # (2,)
    r_c: float                     # coverage radius (m)
    R_b: float                     # UAV-UAV / UAV-gateway backhaul range (m)
    K: int                         # number of UAVs available
    C: float                       # users served per UAV
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        dt = cKDTree(self.demand_xy)
        ct = cKDTree(self.cand_xy)
        # coverage pairs (i, j) with d(i, j) <= r_c
        pairs = ct.query_ball_tree(dt, self.r_c)          # per candidate: list of i
        self.cover_of = [np.array(sorted(p), dtype=int) for p in pairs]  # j -> I_j
        I, J = [], []
        for j, lst in enumerate(self.cover_of):
            I.extend(lst); J.extend([j] * len(lst))
        self.pair_i = np.array(I, dtype=int)
        self.pair_j = np.array(J, dtype=int)
        # backhaul adjacency among candidates
        self.adj = [np.array(sorted(set(a) - {j}), dtype=int)
                    for j, a in enumerate(ct.query_ball_point(self.cand_xy, self.R_b))]
        dg = np.linalg.norm(self.cand_xy - self.gateway_xy, axis=1)
        self.gw_adj = np.where(dg <= self.R_b)[0]
        # directed arcs (u -> v); u = -1 denotes the gateway
        arcs = [(-1, int(v)) for v in self.gw_adj]
        for u, nb in enumerate(self.adj):
            arcs.extend((u, int(v)) for v in nb)
        self.arcs = np.array(arcs, dtype=int).reshape(-1, 2)

    @property
    def nI(self):
        return len(self.w)

    @property
    def nJ(self):
        return len(self.cand_xy)

    def summary(self):
        return dict(nI=self.nI, nJ=self.nJ, pairs=len(self.pair_i),
                    arcs=len(self.arcs), gw_degree=len(self.gw_adj), K=self.K,
                    C=self.C, r_c=round(self.r_c, 1), R_b=self.R_b,
                    population=round(float(self.w.sum())))


def grid_candidates(width, height, spacing, demand_xy=None, r_c=None):
    """Regular grid of hover sites; optionally drop sites covering no demand."""
    xs = np.arange(spacing / 2, width, spacing)
    ys = np.arange(spacing / 2, height, spacing)
    g = np.array([(x, y) for x in xs for y in ys])
    if demand_xy is not None and r_c is not None:
        d, _ = cKDTree(demand_xy).query(g)
        # keep sites that cover demand OR may serve as relays (within 2 r_c)
        g = g[d <= 2 * r_c]
    return g


def build_instance(demand_xy, w, meta, spacing, gateway_xy, r_c, R_b, K, C):
    cand = grid_candidates(meta["width"], meta["height"], spacing, demand_xy, r_c)
    m = dict(meta, spacing=spacing)
    return Instance(demand_xy, w, cand, np.asarray(gateway_xy, float),
                    r_c, R_b, K, C, m)
