"""Graphical abstract: problem -> model -> result, drawn from results/raw/E1.json."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from make_figures import METHODS, TEXT, TEXT2, draw_map, load  # noqa: E402

OUT = ROOT / "graphical_abstract"


def main():
    E1 = load("E1")
    if E1 is None:
        print("E1 missing"); return
    from run_all import make
    inst = make()
    M, pop = E1["methods"], E1["meta"]["population"]

    fig = plt.figure(figsize=(13.33, 5.2))
    fig.patch.set_facecolor("white")
    fig.text(0.02, 0.95, "Where should K drone base stations hover after an earthquake?",
             fontsize=17, weight="bold", color=TEXT, va="top")
    fig.text(0.02, 0.885, "Connectivity-constrained UAV placement, central Antakya (Hatay), "
             "16,132 OpenStreetMap buildings, ~387k residents (estimate)",
             fontsize=10.5, color=TEXT2, va="top")

    # panel 1: problem
    a1 = fig.add_axes([0.015, 0.04, 0.27, 0.74])
    draw_map(a1, inst, [], None, msize=30, demand_s=9)
    a1.set_xticks([]); a1.set_yticks([])
    for s in a1.spines.values():
        s.set_visible(False)
    fig.text(0.02, 0.80, "1  Problem: no cell service, one satellite gateway",
             fontsize=10.5, color=TEXT)
    g = inst.gateway_xy / 1000
    a1.annotate("Gateway\n(VSAT vehicle)", g, xytext=(-75, 20), textcoords="offset points",
                fontsize=8.5, color=TEXT, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.7))
    a1.text(0.02, 0.02, "Blue = residents per 100 m cell", transform=a1.transAxes,
            fontsize=8, color=TEXT2, zorder=10,
            bbox=dict(fc="white", ec="#d0d0d0", lw=0.5, boxstyle="round,pad=0.3"))

    # panel 2: model
    a2 = fig.add_axes([0.30, 0.04, 0.22, 0.74]); a2.axis("off")
    fig.text(0.30, 0.80, "2  Model: MILP + simulated annealing", fontsize=10.5, color=TEXT)
    a2.add_patch(FancyBboxPatch((0.02, 0.06), 0.96, 0.86, boxstyle="round,pad=0.01,rounding_size=0.03",
                                fc="#f5f5f5", ec="#d0d0d0", lw=0.8, transform=a2.transAxes))
    lines = [
        (r"$\max\ \sum_{i,j} w_i\,z_{ij}$", "people served"),
        (r"$z_{ij}\leq x_j,\ \ \sum_i w_i z_{ij}\leq C x_j$", "coverage + capacity"),
        (r"$\sum_j x_j \leq K$", "fleet budget"),
        (r"flow $g\rightarrow$ every UAV", "multi-hop backhaul"),
        (r"$r_c$ = 373 m from LoS model", "air-to-ground physics"),
        ("SA warm start + HiGHS", "incumbent + certified bound"),
    ]
    for k, (eq, note) in enumerate(lines):
        y = 0.85 - k * 0.135
        a2.text(0.07, y, eq, fontsize=11, color=TEXT, transform=a2.transAxes, va="center")
        a2.text(0.07, y - 0.075, note, fontsize=8.5, color=TEXT2, transform=a2.transAxes,
                va="center")
    for x0, x1 in [(0.285, 0.30), (0.52, 0.535)]:
        fig.patches.append(FancyArrowPatch((x0, 0.42), (x1, 0.42), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=14, color=TEXT2))

    # panel 3: result maps
    a3 = fig.add_axes([0.54, 0.10, 0.22, 0.66])
    draw_map(a3, inst, M["mclp"]["sites"], None, msize=26, demand_s=5)
    a3.set_xticks([]); a3.set_yticks([])
    a3.set_title("Backhaul ignored", loc="left", fontsize=10.5, color=TEXT)
    a4 = fig.add_axes([0.765, 0.10, 0.22, 0.66])
    draw_map(a4, inst, M["milp"]["sites"], None, msize=26, demand_s=5)
    a4.set_xticks([]); a4.set_yticks([])
    a4.set_title("Our MILP", loc="left", fontsize=10.5, color=TEXT)
    for ax in (a3, a4):
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(0.54, 0.80, "3  Result (K = 10 UAVs)", fontsize=10.5, color=TEXT)
    ac, sc = M["mclp"]["nominal_pct"], M["mclp"]["connected_pct"]
    a3.text(0.0, -0.03, f"claims {ac:.1f}% → actually serves {sc:.1f}%",
            transform=a3.transAxes, fontsize=9.5, color=TEXT, weight="bold", va="top",
            bbox=dict(fc="white", ec="none", alpha=0.85))
    gap = 100 * (M["milp"]["gap"] or 0)
    tag = "proven optimal" if gap <= 0.011 else f"certified gap \u2264 {gap:.1f}%"
    a4.text(0.0, -0.03, f"serves {M['milp']['connected_pct']:.1f}% ({tag})",
            transform=a4.transAxes, fontsize=9.5, color=TEXT, weight="bold", va="top",
            bbox=dict(fc="white", ec="none", alpha=0.85))
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "graphical_abstract.png", dpi=200)
    fig.savefig(OUT / "graphical_abstract.pdf")
    plt.close(fig)
    print("graphical abstract ->", OUT)


if __name__ == "__main__":
    main()
