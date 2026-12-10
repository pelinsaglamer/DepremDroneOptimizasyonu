"""Air-to-ground channel model (Al-Hourani et al., IEEE WCL 2014).

The mean path loss between a UAV at altitude h and a ground user at horizontal
distance r is a LoS/NLoS mixture:
    PL(h, r) = FSPL(d) + P_LoS(theta) * eta_LoS + (1 - P_LoS(theta)) * eta_NLoS
with d = sqrt(h^2 + r^2), theta = atan(h / r) in degrees and
    P_LoS(theta) = 1 / (1 + a * exp(-b * (theta - a))).
The coverage radius r_c(h) is the largest r with PL(h, r) <= PL_max.
"""
from __future__ import annotations

import numpy as np

C_LIGHT = 3e8

# (a, b, eta_LoS [dB], eta_NLoS [dB]) for 2 GHz, Al-Hourani et al. 2014, Table I
ENVIRONMENTS = {
    "suburban": (4.88, 0.43, 0.1, 21.0),
    "urban": (9.61, 0.16, 1.0, 20.0),
    "dense_urban": (12.08, 0.11, 1.6, 23.0),
    "highrise_urban": (27.23, 0.08, 2.3, 34.0),
}


def p_los(h, r, env="urban"):
    a, b, _, _ = ENVIRONMENTS[env]
    theta = np.degrees(np.arctan2(h, np.maximum(r, 1e-9)))
    return 1.0 / (1.0 + a * np.exp(-b * (theta - a)))


def path_loss_db(h, r, f_hz=2e9, env="urban"):
    _, _, eta_los, eta_nlos = ENVIRONMENTS[env]
    d = np.sqrt(np.asarray(h, float) ** 2 + np.asarray(r, float) ** 2)
    fspl = 20 * np.log10(4 * np.pi * f_hz * d / C_LIGHT)
    pl = p_los(h, r, env)
    return fspl + pl * eta_los + (1 - pl) * eta_nlos


def coverage_radius(h, pl_max_db=105.0, f_hz=2e9, env="urban", r_max=20_000.0):
    """Largest horizontal radius with mean path loss <= pl_max_db (bisection).

    Path loss is increasing in r for fixed h in all tabulated environments,
    so bisection on [0, r_max] is exact up to tolerance. Returns 0 if even the
    point directly below the UAV is out of budget.
    """
    if path_loss_db(h, 0.0, f_hz, env) > pl_max_db:
        return 0.0
    lo, hi = 0.0, r_max
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if path_loss_db(h, mid, f_hz, env) <= pl_max_db:
            lo = mid
        else:
            hi = mid
    return lo


def optimal_altitude(pl_max_db=105.0, f_hz=2e9, env="urban", h_grid=None):
    """Altitude maximising r_c (grid search) -> (h*, r_c(h*))."""
    if h_grid is None:
        h_grid = np.arange(10, 3001, 5.0)
    radii = np.array([coverage_radius(h, pl_max_db, f_hz, env) for h in h_grid])
    k = int(np.argmax(radii))
    return float(h_grid[k]), float(radii[k])
