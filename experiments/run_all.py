"""Reproduce every number, table and figure in the paper.

    python experiments/run_all.py            # run all experiments (parallel) + figures
    python experiments/run_all.py --only E2  # one experiment
    python experiments/run_all.py --figures  # only redraw figures/tables from results/raw

Each experiment writes results/raw/<ID>.json; figures and LaTeX tables are then
produced by experiments/make_figures.py from those files alone.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402

import config as cfg  # noqa: E402
from uavnet.channel import ENVIRONMENTS, coverage_radius, optimal_altitude  # noqa: E402
from uavnet.data import load_antakya_demand  # noqa: E402
from uavnet.evaluate import connected_component, evaluate, single_failure  # noqa: E402
from uavnet.heuristics import (connected_greedy, naive_kmeans,  # noqa: E402
                               simulated_annealing)
from uavnet.instance import build_instance  # noqa: E402
from uavnet.milp import row_generation, solve  # noqa: E402

RAW = ROOT / "results" / "raw"
_DEMAND = None


def demand():
    global _DEMAND
    if _DEMAND is None:
        _DEMAND = load_antakya_demand()
    return _DEMAND


def make(**over):
    p = dict(cfg.DEFAULT, **over)
    xy, w, meta = demand()
    return build_instance(xy, w, meta, **p)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if np.isnan(f) else (str(f) if np.isinf(f) else f)
    return o


def save(eid, data):
    RAW.mkdir(parents=True, exist_ok=True)
    import highspy
    data = dict(data, _env=dict(python=platform.python_version(), scipy=scipy.__version__,
                                highs=highspy.Highs().version(),
                                machine=platform.machine(), processor=platform.processor(),
                                when=time.strftime("%Y-%m-%d %H:%M:%S")))
    (RAW / f"{eid}.json").write_text(json.dumps(_clean(data), indent=1))


# ------------------------------------------------------------------ helpers
def timed(f, *a, **k):
    t = time.perf_counter(); out = f(*a, **k)
    return out, time.perf_counter() - t


def run_milp(inst, tl, **kw):
    r = solve(inst, time_limit=tl, **kw)
    ev = evaluate(inst, r["sites"])
    return dict(sites=r["sites"], obj=r["obj"], bound=r["bound"], gap=r["gap"],
                status=str(r["status"]), warm_obj=r.get("warm_obj"), t=r["t_solve"], t_build=r["t_build"],
                nodes=r.get("nodes"), n_vars=r["n_vars"], n_cons=r["n_cons"], **ev)


def run_heur(inst, f, **kw):
    s, t = timed(f, inst, **kw)
    return dict(sites=s, t=t, **evaluate(inst, s))


def run_sa(inst, seeds=(0,), K=None):
    runs = []
    for sd in seeds:
        s, t = timed(simulated_annealing, inst, K=K, iters=cfg.SA_ITERS, seed=sd)
        runs.append(dict(sites=s, t=t, seed=sd, **evaluate(inst, s)))
    best = max(runs, key=lambda r: r["connected"])
    vals = [r["connected"] for r in runs]
    return dict(best, mean=float(np.mean(vals)), std=float(np.std(vals)),
                t_mean=float(np.mean([r["t"] for r in runs])), all=vals)


def core_methods(inst, tl, sa_seeds=(0,), naive=True, cold=False):
    """M0/M1 baselines, M4 greedy, M5 SA, M2 MILP warm-started from SA,
    optionally M2 cold (no incumbent), M3 LP bound."""
    out = {}
    if naive:
        out["kmeans"] = run_heur(inst, naive_kmeans)
        out["mclp"] = run_milp(inst, tl, connectivity=False)
    out["greedy"] = run_heur(inst, connected_greedy)
    out["sa"] = run_sa(inst, sa_seeds)
    out["milp"] = run_milp(inst, tl, warm_sites=out["sa"]["sites"])
    if cold:
        out["milp_cold"] = run_milp(inst, tl)
    lp = solve(inst, relax=True)
    out["lp"] = dict(bound=lp["obj"], t=lp["t_solve"])
    return out


# ------------------------------------------------------------------ experiments
def E1():
    """Headline instance: all methods, maps, Table I."""
    inst = make()
    res = core_methods(inst, cfg.TL_MAIN, cfg.SA_SEEDS, cold=True)
    xy, w, meta = demand()
    save("E1", dict(instance=inst.summary(), meta=meta, methods=res))


def E2():
    """Coverage vs fleet size K (Pareto front)."""
    rows = []
    for K in cfg.K_SWEEP:
        inst = make(K=K)
        r = core_methods(inst, cfg.TL_SWEEP)
        rows.append(dict(K=K, **{m: {k: v for k, v in d.items() if k != "sites"}
                                 for m, d in r.items()}))
        print("E2 K", K, flush=True)
    save("E2", dict(rows=rows, population=float(demand()[1].sum())))


def E3():
    """Scaling with the candidate grid + valid-inequality ablation."""
    rows = []
    for sp in cfg.SPACING_SWEEP:
        inst = make(spacing=sp)
        r = core_methods(inst, cfg.TL_SCALE, naive=False, cold=True)
        row = dict(spacing=sp, nJ=inst.nJ, **{m: {k: v for k, v in d.items() if k != "sites"}
                                             for m, d in r.items()})
        if sp in cfg.ABLATION_SPACINGS:
            nc = run_milp(inst, cfg.TL_SCALE, neighbor_cut=False,
                          warm_sites=r["sa"]["sites"])
            row["milp_nocut"] = {k: v for k, v in nc.items() if k != "sites"}
            lpn = solve(inst, relax=True, neighbor_cut=False)
            row["lp_nocut"] = dict(bound=lpn["obj"])
        rows.append(row)
        print("E3 spacing", sp, flush=True)
    save("E3", dict(rows=rows))


def _sweep(name, values, build):
    rows = []
    for v in values:
        inst = build(v)
        r = core_methods(inst, cfg.TL_SWEEP, naive=False)
        rows.append(dict(value=v, r_c=inst.r_c, **{m: {k: x for k, x in d.items() if k != "sites"}
                                                   for m, d in r.items()}))
        print(name, v, flush=True)
    return rows


def E4():
    """Sensitivity: backhaul range, capacity, altitude, gateway location."""
    out = dict(
        R_b=_sweep("R_b", cfg.RB_SWEEP, lambda v: make(R_b=v)),
        C=_sweep("C", cfg.C_SWEEP, lambda v: make(C=v)),
        h=_sweep("h", cfg.H_SWEEP,
                 lambda v: make(r_c=coverage_radius(v, cfg.PL_MAX, cfg.FREQ, cfg.ENV))),
        gateway=_sweep("gw", list(cfg.GATEWAYS), lambda v: make(gateway_xy=cfg.GATEWAYS[v])),
    )
    save("E4", out)


def _articulation(inst, sites):
    G = nx.Graph()
    S = [int(s) for s in sites]
    G.add_nodes_from(S + [-1])
    Sset = set(S)
    for u in S:
        for v in inst.adj[u]:
            if int(v) in Sset:
                G.add_edge(u, int(v))
    for v in inst.gw_adj:
        if int(v) in Sset:
            G.add_edge(-1, int(v))
    return len([a for a in nx.articulation_points(G) if a != -1])


def E5():
    """Robustness to a single UAV failure; price of the degree-2 safeguard."""
    inst = make()
    res = dict(greedy=run_heur(inst, connected_greedy), sa=run_sa(inst, (0,)))
    res["milp"] = run_milp(inst, cfg.TL_MAIN, warm_sites=res["sa"]["sites"])
    res["milp_deg2"] = run_milp(inst, cfg.TL_MAIN, robust_degree=True)
    for d in res.values():
        exp, worst = single_failure(inst, d["sites"])
        d.update(fail_mean=exp, fail_worst=worst,
                 n_articulation=_articulation(inst, d["sites"]))
    save("E5", dict(methods=res, population=float(inst.w.sum())))


def E6():
    """Channel model: coverage radius vs altitude."""
    hs = np.arange(10, 1001, 10.0)
    curves = {env: [coverage_radius(h, cfg.PL_MAX, cfg.FREQ, env) for h in hs]
              for env in ENVIRONMENTS}
    opt = {env: optimal_altitude(cfg.PL_MAX, cfg.FREQ, env) for env in ENVIRONMENTS}
    save("E6", dict(h=hs, curves=curves, optimum=opt, altitude=cfg.ALTITUDE,
                    r_c=cfg.R_C, pl_max=cfg.PL_MAX))


def E7():
    """Alternative exact method: row generation with node-separator cuts."""
    inst = make()
    r = row_generation(inst, time_limit=cfg.TL_MAIN)
    save("E7", dict(solved=r["solved"], obj=r["obj"], t=r["t"], traj=r["traj"]))


EXPERIMENTS = dict(E1=E1, E2=E2, E3=E3, E4=E4, E5=E5, E6=E6, E7=E7)


def _run(eid):
    t = time.perf_counter()
    EXPERIMENTS[eid]()
    return eid, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--figures", action="store_true", help="only redraw figures")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    if not a.figures:
        ids = a.only or list(EXPERIMENTS)
        demand()  # download / cache data once before forking
        with ProcessPoolExecutor(max_workers=min(a.jobs, len(ids))) as ex:
            for eid, t in ex.map(_run, ids):
                print(f"[done] {eid} in {t:.0f}s", flush=True)
    import make_figures
    make_figures.main()


if __name__ == "__main__":
    main()
