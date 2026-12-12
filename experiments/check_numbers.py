"""Check every number quoted in the paper text against results/raw/*.json.

    python experiments/check_numbers.py

Each claim is (where, description, value recomputed from the raw results,
value written in the paper, tolerance). The script prints a table and exits
with status 1 if any claim is off by more than its tolerance. Tables and
figures are generated directly from the raw results and need no check.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"


def load(eid):
    return json.loads((RAW / f"{eid}.json").read_text())


def num(x):
    return float("inf") if x in ("inf", None) else float(x)


E1, E2, E3, E4, E5, E7 = (load(e) for e in ["E1", "E2", "E3", "E4", "E5", "E7"])
POP = E1["meta"]["population"]
pct = lambda v: 100 * num(v) / POP  # noqa: E731


def best_bound(r):
    b = [num(r[m]["bound"]) for m in ("milp", "milp_cold", "milp_nocut") if m in r]
    return min(b)


def gap_pct(r, m):
    return 100 * num(r[m]["gap"])


M = E1["methods"]
bb1 = pct(best_bound(M))
claims = []


def c(where, what, value, paper, tol=0.05):
    claims.append((where, what, float(value), float(paper), tol))


# ---------------------------------------------------------------- data
c("Setup", "residents (thousands)", POP / 1000, 387.163, 0.01)
c("Setup", "demand points |I|", E1["instance"]["nI"], 1332, 0)
c("Setup", "candidate sites |J|", E1["instance"]["nJ"], 221, 0)

# ---------------------------------------------------------------- E1
c("VI-A", "MCLP claimed %", M["mclp"]["nominal_pct"], 43.2)
c("VI-A", "k-means claimed %", M["kmeans"]["nominal_pct"], 37.8)
c("VI-A", "MCLP served %", M["mclp"]["connected_pct"], 0.0)
c("VI-A", "k-means served %", M["kmeans"]["connected_pct"], 0.0)
c("VI-A", "greedy served %", M["greedy"]["connected_pct"], 29.7)
c("VI-A", "SA best served %", M["sa"]["connected_pct"], 31.8)
c("VI-A", "MILP served %", M["milp"]["connected_pct"], 31.97, 0.005)
c("VI-A", "best dual bound %", bb1, 34.84, 0.005)
c("VI-A", "price of connectivity, lower (pp)", M["mclp"]["nominal_pct"] - bb1, 8.4)
c("VI-A", "price of connectivity, upper (pp)",
  M["mclp"]["nominal_pct"] - M["milp"]["connected_pct"], 11.3)

# ---------------------------------------------------------------- E2
rows = {r["K"]: r for r in E2["rows"]}
c("VI-B", "served % at K=2", pct(rows[2]["milp"]["connected"]), 0.7)
c("VI-B", "served % at K=4", pct(rows[4]["milp"]["connected"]), 9.0)
c("VI-B", "served % at K=20", pct(rows[20]["milp"]["connected"]), 64.5)
slope = np.polyfit([k for k in rows if k >= 4],
                   [pct(rows[k]["milp"]["connected"]) for k in rows if k >= 4], 1)[0]
c("VI-B", "pp per extra UAV (fit, K>=4)", slope / 1, 3.5, 0.1)
c("VI-B", "largest K solved to optimality",
  max(k for k, r in rows.items() if r["milp"]["status"] == "Optimal"), 6, 0)
c("VI-B", "smallest K stopped at limit",
  min(k for k, r in rows.items() if r["milp"]["status"] != "Optimal"), 8, 0)
lim = [k for k, r in rows.items() if r["milp"]["status"] != "Optimal"]
c("VI-B", "max certified gap % (K>=8)", max(gap_pct(rows[k], "milp") for k in lim), 15, 0.5)
c("VI-B", "min certified gap % (K>=8)", min(gap_pct(rows[k], "milp") for k in lim), 4, 0.5)
gl = {k: pct(r["milp"]["connected"] - r["greedy"]["connected"]) for k, r in rows.items()}
c("VI-B", "greedy optimal up to K (max K with loss<0.05pp, contiguous)",
  max(k for k in sorted(rows) if all(gl[j] < 0.05 for j in rows if j <= k)), 4, 0)
c("VI-B", "greedy worst loss (pp)", max(gl.values()), 3.7)
c("VI-B", "K of greedy worst loss", max(gl, key=gl.get), 8, 0)
c("VI-B", "SA worst loss vs MILP (pp)",
  max(pct(r["milp"]["connected"] - r["sa"]["connected"]) for r in rows.values()), 1.9)
c("VI-B", "baselines served % for all K (max)",
  max(max(pct(r["mclp"]["connected"]), pct(r["kmeans"]["connected"])) for r in rows.values()), 0.0)

# ---------------------------------------------------------------- E3
R3 = E3["rows"]
small = [r for r in R3 if r["nJ"] <= 119]
c("VI-C", "grids with |J|<=119 all optimal (1=yes)",
  all(r["milp"]["status"] == "Optimal" and r["milp_cold"]["status"] == "Optimal" for r in small), 1, 0)
c("VI-C", "max solve time on |J|<=119 (s)",
  max(max(r["milp"]["t"], r["milp_cold"]["t"]) for r in small), 26, 1)
big = [r for r in R3 if r["nJ"] >= 221]
gaps = [g for r in big for g in (gap_pct(r, "milp"), gap_pct(r, "milp_cold"))]
c("VI-C", "min gap % on |J|>=221", min(gaps), 12, 0.5)
c("VI-C", "max gap % on |J|>=221", max(gaps), 22, 0.5)
lpg = [100 * (num(r["lp"]["bound"]) - max(num(r["milp"]["connected"]), num(r["milp_cold"]["connected"])))
       / max(num(r["milp"]["connected"]), num(r["milp_cold"]["connected"])) for r in big]
c("VI-C", "min LP gap % on |J|>=221", min(lpg), 14, 0.5)
c("VI-C", "max LP gap % on |J|>=221", max(lpg), 16, 0.5)
bs = {r["spacing"]: max(pct(r[m]["connected"]) for m in ("milp", "milp_cold", "sa", "greedy")) for r in R3}
c("VI-C", "best served % at s=500", bs[500.0], 29.6)
c("VI-C", "best served % at s=200", bs[200.0], 34.5)
r200 = [r for r in R3 if r["spacing"] == 200.0][0]
r300 = [r for r in R3 if r["spacing"] == 300.0][0]
c("VI-C", "s=200 cold served %", pct(r200["milp_cold"]["connected"]), 31.9)
c("VI-C", "s=200 cold gap %", gap_pct(r200, "milp_cold"), 21.5)
c("VI-C", "s=200 warm served %", pct(r200["milp"]["connected"]), 34.5)
c("VI-C", "s=200 warm gap %", gap_pct(r200, "milp"), 12.5)
c("VI-C", "s=300 cold served %", pct(r300["milp_cold"]["connected"]), 31.97, 0.005)
c("VI-C", "s=300 warm served %", pct(r300["milp"]["connected"]), 31.4)
abl = [r for r in R3 if "lp_nocut" in r]
tight = [100 * (num(r["lp_nocut"]["bound"]) - num(r["lp"]["bound"])) / num(r["lp_nocut"]["bound"]) for r in abl]
c("VI-C", "cut LP tightening min %", min(tight), 0.2)
c("VI-C", "cut LP tightening max %", max(tight), 1.8)
r119 = [r for r in R3 if r["nJ"] == 119][0]
c("VI-C", "|J|=119 time with cut (s)", r119["milp"]["t"], 12, 0.5)
c("VI-C", "|J|=119 time without cut (s)", r119["milp_nocut"]["t"], 17, 0.5)
c("VI-C", "E7 rounds", len(E7["traj"]), 15, 0)
c("VI-C", "E7 first bound %", pct(E7["traj"][0]["bound"]), 41.9)
c("VI-C", "E7 last bound %", pct(E7["traj"][-1]["bound"]), 40.2)
c("VI-C", "E7 solved (0=no)", bool(E7["solved"]), 0, 0)
c("VI-C", "E1 flow LP bound %", pct(M["lp"]["bound"]), 37.1)
c("VI-C", "SA max time over grids (s)", max(r["sa"]["t"] for r in R3), 2, 0.5)
c("VI-C", "SA max loss vs best MILP (pp)",
  max(pct(max(num(r["milp"]["connected"]), num(r["milp_cold"]["connected"])) - num(r["sa"]["connected"])) for r in R3), 0.9)
c("VI-A", "SA seed std (pp, E1)", pct(M["sa"]["std"]), 0.3)
gls = [pct(max(num(r["milp"]["connected"]), num(r["milp_cold"]["connected"])) - num(r["greedy"]["connected"])) for r in R3]
c("VI-C", "greedy min loss (pp)", min(gls), 0.2)
c("VI-C", "greedy max loss (pp)", max(gls), 3.5)

# ---------------------------------------------------------------- E4
def sweep(name, v):
    r = [r for r in E4[name] if r["value"] == v][0]
    return r, max(pct(r[m]["connected"]) for m in ("milp", "sa", "greedy"))


c("VI-D", "R_b=800 served %", sweep("R_b", 800.0)[1], 31.4)
c("VI-D", "R_b=500 served %", sweep("R_b", 500.0)[1], 19.1)
r, v = sweep("R_b", 1300.0)
c("VI-D", "R_b=1300 served %", v, 39.9)
c("VI-D", "R_b=1300 MILP optimal (1=yes)", r["milp"]["status"] == "Optimal", 1, 0)
c("VI-D", "R_b=1300 LP - MILP (pp)", pct(num(r["lp"]["bound"]) - num(r["milp"]["connected"])), 0.0, 0.05)
r, v = sweep("C", 10000.0)
c("VI-D", "C=10000 served %", v, 21.4)
c("VI-D", "C=10000 fleet capacity %", 100 * 10 * 10000 / POP, 25.8)
c("VI-D", "C>=20000 spread (pp)",
  np.ptp([sweep("C", x)[1] for x in (20000.0, 30000.0, "inf")]), 0.0, 0.05)
r, v = sweep("h", 60.0)
c("VI-D", "h=60 r_c (m)", r["r_c"], 279, 0.5)
c("VI-D", "h=60 served %", v, 18.4)
r, v = sweep("h", 200.0)
c("VI-D", "h=200 r_c (m)", r["r_c"], 499, 0.5)
c("VI-D", "h=200 served %", v, 40.5)
c("VI-D", "gateway SE served %", sweep("gateway", "SE outskirts")[1], 32.0)
c("VI-D", "gateway W served %", sweep("gateway", "W edge")[1], 39.8)
c("VI-D", "gateway centre served %", sweep("gateway", "city centre")[1], 40.3)

# ---------------------------------------------------------------- E5
R5 = E5["methods"]
p5 = lambda v: 100 * num(v) / E5["population"]  # noqa: E731
c("VI-E", "MILP articulation points", R5["milp"]["n_articulation"], 7, 0)
c("VI-E", "MILP served %", p5(R5["milp"]["connected"]), 32.0)
c("VI-E", "MILP expected % after failure", p5(R5["milp"]["fail_mean"]), 16.5)
c("VI-E", "MILP worst % after failure", p5(R5["milp"]["fail_worst"]), 0.0)
c("VI-E", "deg-2 coverage cost (pp)", p5(R5["milp"]["connected"]) - p5(R5["milp_deg2"]["connected"]), 1.3)
c("VI-E", "deg-2 expected % after failure", p5(R5["milp_deg2"]["fail_mean"]), 16.3)
c("VI-E", "deg-2 worst % after failure", p5(R5["milp_deg2"]["fail_worst"]), 0.0)
c("VI-E", "deg-2 articulation points", R5["milp_deg2"]["n_articulation"], 6, 0)


def main():
    bad = 0
    print(f"{'where':6} {'claim':52} {'data':>9} {'paper':>9}  ok")
    for where, what, val, paper, tol in claims:
        ok = abs(val - paper) <= tol + 1e-9
        bad += not ok
        print(f"{where:6} {what:52} {val:9.3f} {paper:9.3f}  {'OK' if ok else 'MISMATCH'}")
    print(f"\n{len(claims) - bad}/{len(claims)} claims match")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
