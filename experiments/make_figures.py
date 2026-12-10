"""Draw every figure and LaTeX table of the paper from results/raw/*.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
RAW = ROOT / "results" / "raw"
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"

# ---------------------------------------------------------------- style
# Categorical slots in fixed order (reference palette, light mode). Colour
# follows the method everywhere in the paper.
METHODS = {
    "milp":   ("MILP (exact)",          "#257de0"),
    "sa":     ("Simulated annealing",   "#f47230"),
    "greedy": ("Connected greedy",      "#00b894"),
    "mclp":   ("MCLP, no backhaul",     "#f2a600"),
    "kmeans": ("k-means placement",     "#ee7fac"),
}
LP_COLOR = "#666666"
CRITICAL = "#dc3c3d"          # status colour: disconnected UAV (always with x + label)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
COL1, COL2 = 3.5, 7.16      # IEEE column / page width (in)

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 4, "savefig.bbox": "tight", "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def load(eid):
    p = RAW / f"{eid}.json"
    return json.loads(p.read_text()) if p.exists() else None


def num(v):
    return float(v) if v is not None else np.nan


def savefig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


# ---------------------------------------------------------------- maps
def draw_map(ax, inst, sites, title=None, show_disks=True, legend=False, msize=18):
    from uavnet.evaluate import connected_component
    xy, w = inst.demand_xy, inst.w
    ax.scatter(xy[:, 0] / 1000, xy[:, 1] / 1000, c=w, cmap=BLUES, s=3.2, marker="s",
               linewidths=0, vmin=0, vmax=np.percentile(w, 99), zorder=1)
    sites = np.asarray(sites, dtype=int)
    conn = set(connected_component(inst, sites).tolist())
    P = inst.cand_xy / 1000
    g = inst.gateway_xy / 1000
    # backhaul links among connected UAVs and to the gateway
    for u in sites:
        if u not in conn:
            continue
        for v in inst.adj[u]:
            if v in conn and v > u:
                ax.plot(*zip(P[u], P[v]), color=TEXT, lw=0.8, zorder=3)
        if u in set(inst.gw_adj.tolist()):
            ax.plot(*zip(P[u], g), color=TEXT, lw=0.8, zorder=3)
    for u in sites:
        ok = u in conn
        if show_disks:
            ax.add_patch(plt.Circle(P[u], inst.r_c / 1000, fill=ok, alpha=0.18 if ok else 1,
                                    fc="#f47230" if ok else "none",
                                    ec=TEXT2 if ok else CRITICAL, lw=0.6,
                                    ls="-" if ok else "--", zorder=2))
        if ok:
            ax.scatter(*P[u], s=msize, marker="o", c="#191919", edgecolors="white",
                       linewidths=1.0, zorder=4)
        else:
            ax.scatter(*P[u], s=msize * 1.3, marker="X", c=CRITICAL, edgecolors="white",
                       linewidths=0.8, zorder=4)
    ax.scatter(*g, s=msize * 4, marker="*", c="#191919", edgecolors="white",
               linewidths=1.0, zorder=5)
    ax.set_aspect("equal")
    ax.set_xlim(-0.1, inst.meta["width"] / 1000 + 0.1)
    ax.set_ylim(-0.1, inst.meta["height"] / 1000 + 0.1)
    ax.grid(False)
    ax.tick_params(length=2)
    if title:
        ax.set_title(title, loc="left")
    if legend:
        from matplotlib.lines import Line2D
        h = [Line2D([], [], marker="*", ls="", mfc="#191919", mec="white", ms=9, label="Gateway"),
             Line2D([], [], marker="o", ls="", mfc="#191919", mec="white", ms=5,
                    label="UAV, connected"),
             Line2D([], [], marker="X", ls="", mfc=CRITICAL, mec="white", ms=6,
                    label="UAV, no backhaul"),
             Line2D([], [], color=TEXT, lw=0.8, label="Backhaul link")]
        return h
    return None


def fig_maps(E1):
    from run_all import make
    inst = make()
    M = E1["methods"]
    order = ["kmeans", "mclp", "greedy", "milp"]
    fig, axes = plt.subplots(1, 4, figsize=(COL2, 2.25), sharey=True)
    handles = None
    for ax, m in zip(axes, order):
        d = M[m]
        t = (f"{METHODS[m][0]}\nserved {d['connected_pct']:.1f}%"
             + (f" (claims {d['nominal_pct']:.1f}%)"
                if d["nominal_pct"] - d["connected_pct"] > 0.05 else ""))
        h = draw_map(ax, inst, d["sites"], t, legend=(m == "milp"))
        handles = h or handles
        ax.set_xlabel("x (km)")
    axes[0].set_ylabel("y (km)")
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07))
    fig.subplots_adjust(wspace=0.08)
    savefig(fig, "fig_maps")


# ---------------------------------------------------------------- K sweep
def fig_k(E2):
    rows, pop = E2["rows"], E2["population"]
    K = [r["K"] for r in rows]
    pct = lambda m, key="connected": [100 * num(r[m][key]) / pop for r in rows]  # noqa
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    ax.plot(K, [100 * num(r["lp"]["bound"]) / pop for r in rows], color=LP_COLOR,
            ls=":", lw=1.2, label="LP relaxation bound")
    ax.plot(K, pct("mclp", "nominal"), color=METHODS["mclp"][1], ls="--", lw=1.2,
            label="MCLP, claimed")
    for m in ["milp", "sa", "greedy", "mclp", "kmeans"]:
        lab = METHODS[m][0] + (", actually served" if m in ("mclp", "kmeans") else "")
        ax.plot(K, pct(m), color=METHODS[m][1], marker="o", ms=3, label=lab,
                lw=2 if m == "milp" else 1.4)
    ax.set_xlabel("Fleet size K (UAVs)")
    ax.set_ylabel("Population served (%)")
    ax.set_xticks(K)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", fontsize=6.3)
    savefig(fig, "fig_k")


# ---------------------------------------------------------------- scaling
def fig_scaling(E3):
    rows = E3["rows"]
    nJ = [r["nJ"] for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL1, 1.9))
    a1.plot(nJ, [r["milp"]["t"] for r in rows], color=METHODS["milp"][1], marker="o",
            label="with neighbour cut")
    ab = [r for r in rows if "milp_nocut" in r]
    a1.plot([r["nJ"] for r in ab], [r["milp_nocut"]["t"] for r in ab], color=METHODS["milp"][1],
            marker="s", ls="--", lw=1.2, label="without")
    for m in ["sa", "greedy"]:
        a1.plot(nJ, [r[m].get("t_mean", r[m]["t"]) for r in rows], color=METHODS[m][1],
                marker="o", lw=1.2, label=METHODS[m][0].split()[-1])
    tl = max(r["milp"]["t"] for r in rows)
    a1.set_yscale("log"); a1.set_xlabel("Candidate sites |J|"); a1.set_ylabel("Time (s)")
    a1.legend(fontsize=5.8, loc="lower right")
    # gap of each method to the best known upper bound (MILP dual bound)
    for m in ["milp", "sa", "greedy"]:
        g = [100 * (num(r["milp"]["bound"]) - num(r[m]["connected"])) / num(r["milp"]["bound"])
             for r in rows]
        a2.plot(nJ, g, color=METHODS[m][1], marker="o", lw=2 if m == "milp" else 1.2,
                label=METHODS[m][0].split()[-1] if m != "milp" else "MILP")
    a2.set_xlabel("Candidate sites |J|"); a2.set_ylabel("Gap to MILP bound (%)")
    a2.set_ylim(bottom=0)
    a2.legend(fontsize=5.8)
    fig.tight_layout(w_pad=0.6)
    savefig(fig, "fig_scaling")
    return tl


# ---------------------------------------------------------------- sensitivity
def fig_sensitivity(E4, pop):
    panels = [("R_b", "Backhaul range $R_b$ (m)"), ("C", "Capacity C (residents/UAV)"),
              ("h", "Altitude h (m)")]
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 1.8), sharey=True)
    for ax, (key, lab) in zip(axes, panels):
        rows = E4[key]
        xs = list(range(len(rows)))
        ticks = []
        for r in rows:
            v = r["value"]
            if key == "C":
                ticks.append("$\\infty$" if v == "inf" else f"{float(v)/1000:.0f}k")
            elif key == "h":
                ticks.append(f"{float(v):.0f}\n($r_c$={r['r_c']:.0f})")
            else:
                ticks.append(f"{float(v):.0f}")
        for m in ["milp", "sa", "greedy"]:
            ax.plot(xs, [100 * num(r[m]["connected"]) / pop for r in rows],
                    color=METHODS[m][1], marker="o", lw=2 if m == "milp" else 1.2,
                    label=METHODS[m][0])
        ax.plot(xs, [100 * num(r["lp"]["bound"]) / pop for r in rows], color=LP_COLOR,
                ls=":", lw=1.2, label="LP bound")
        ax.set_xticks(xs); ax.set_xticklabels(ticks, fontsize=6.3)
        ax.set_xlabel(lab)
    axes[0].set_ylabel("Population served (%)")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(fontsize=6, loc="lower right")
    fig.tight_layout(w_pad=0.5)
    savefig(fig, "fig_sensitivity")


# ---------------------------------------------------------------- channel
def fig_channel(E6):
    fig, ax = plt.subplots(figsize=(COL1, 1.9))
    names = {"suburban": "Suburban", "urban": "Urban", "dense_urban": "Dense urban",
             "highrise_urban": "High-rise urban"}
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    for (env, lab), c in zip(names.items(), cols):
        ax.plot(E6["h"], np.array(E6["curves"][env]) / 1000, color=c, lw=1.6, label=lab)
    ax.axvline(E6["altitude"], color=TEXT2, lw=0.8, ls=":")
    ax.annotate(f"h = {E6['altitude']:.0f} m\n$r_c$ = {E6['r_c']:.0f} m",
                (E6["altitude"], E6["r_c"] / 1000), xytext=(8, 18),
                textcoords="offset points", fontsize=6.5, color=TEXT,
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6))
    ax.set_xlabel("UAV altitude h (m)")
    ax.set_ylabel("Coverage radius $r_c$ (km)")
    ax.legend(fontsize=6.3, loc="upper right", ncol=2)
    ax.set_ylim(bottom=0)
    savefig(fig, "fig_channel")


# ---------------------------------------------------------------- tables
def fmt_t(t):
    return f"{t:.2f}" if t < 10 else f"{t:.0f}"


def table_methods(E1):
    M, pop = E1["methods"], E1["meta"]["population"]
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Method & Claimed & Served & Conn. & Time & Gap \\",
             r" & (\%) & (\%) & UAVs & (s) & (\%) \\", r"\midrule"]
    ub = num(M["milp"]["bound"])
    for m in ["kmeans", "mclp", "greedy", "sa", "milp"]:
        d = M[m]
        served = 100 * d["connected"] / pop
        if m == "sa":
            served_s = f"{served:.2f} ({100*d['mean']/pop:.2f}$\\pm${100*d['std']/pop:.2f})"
            t = d["t_mean"]
        else:
            served_s = f"{served:.2f}"
            t = d["t"]
        gap = 100 * (ub - d["connected"]) / ub
        lines.append(f"{METHODS[m][0]} & {d['nominal_pct']:.2f} & {served_s} & "
                     f"{d['n_connected']}/{d['n_uav']} & {fmt_t(t)} & {gap:.2f} \\\\")
    lines.append(r"\midrule")
    lines.append(f"LP relaxation (bound) & -- & {100*num(M['lp']['bound'])/pop:.2f} & -- & "
                 f"{fmt_t(M['lp']['t'])} & -- \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "table_methods.tex").write_text("\n".join(lines) + "\n")


def table_robust(E5):
    M, pop = E5["methods"], E5["population"]
    names = {"greedy": "Connected greedy", "sa": "Simulated annealing",
             "milp": "MILP (P)", "milp_deg2": "MILP (P) + degree-2"}
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Placement & Served & After 1 failure & Worst & Cut \\",
             r" & (\%) & mean (\%) & (\%) & UAVs \\", r"\midrule"]
    for m in ["greedy", "sa", "milp", "milp_deg2"]:
        d = M[m]
        lines.append(f"{names[m]} & {100*d['connected']/pop:.2f} & "
                     f"{100*d['fail_mean']/pop:.2f} & {100*d['fail_worst']/pop:.2f} & "
                     f"{d['n_articulation']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "table_robust.tex").write_text("\n".join(lines) + "\n")


def table_scaling(E3):
    lines = [r"\begin{tabular}{rrrrrrr}", r"\toprule",
             r"$|J|$ & vars & cons & LP gap & Time (s) & Time (s) & MIP gap \\",
             r" & & & (\%) & cut & no cut & (\%) \\", r"\midrule"]
    for r in E3["rows"]:
        lpg = 100 * (num(r["lp"]["bound"]) - num(r["milp"]["obj"])) / num(r["milp"]["obj"])
        nc = fmt_t(r["milp_nocut"]["t"]) if "milp_nocut" in r else "--"
        lines.append(f"{r['nJ']} & {r['milp']['n_vars']} & {r['milp']['n_cons']} & {lpg:.1f} & "
                     f"{fmt_t(r['milp']['t'])} & {nc} & {100*num(r['milp']['gap']):.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "table_scaling.tex").write_text("\n".join(lines) + "\n")


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    E1, E2, E3, E4, E5, E6 = (load(e) for e in ["E1", "E2", "E3", "E4", "E5", "E6"])
    if E6: fig_channel(E6)                              # noqa: E701
    if E1: fig_maps(E1); table_methods(E1)              # noqa: E701,E702
    if E2: fig_k(E2)                                    # noqa: E701
    if E3: fig_scaling(E3); table_scaling(E3)           # noqa: E701,E702
    if E4: fig_sensitivity(E4, E1["meta"]["population"] if E1 else E2["population"])  # noqa
    if E5: table_robust(E5)                             # noqa: E701
    if E1:
        import graphical_abstract
        graphical_abstract.main()
    print("figures ->", FIG, "| tables ->", TAB)


if __name__ == "__main__":
    main()
