import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT = Path(__file__).resolve().parents[1]; FIG = ROOT / "figures"
plt.rcParams.update({"font.size": 7, "font.family": "serif"})
# architecture (two rows, larger type for a 3.4-inch column)
fig, ax = plt.subplots(figsize=(3.45, 2.35)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 70)
row1 = [("Public evidence\nUSGS, GDACS,\nGDELT", 2), ("Risk detection\ndeterministic parser", 35), ("Audit\nclaims, sources", 68)]
row2 = [("Causal Analysis\nexposure and\nDoWhy effect", 68), ("Logistics Impact\nregional losses", 35), ("Response\nMILP and\ntwin check", 2)]
W, Hh = 30, 15
def box(t, x, y, fc="#eef3fb", ec="#2b4c7e"):
    ax.add_patch(FancyBboxPatch((x, y), W, Hh, boxstyle="round,pad=0.6", fc=fc, ec=ec, lw=0.8))
    ax.text(x + W / 2, y + Hh / 2, t, ha="center", va="center", fontsize=5.8, linespacing=1.15)
for t, x in row1: box(t, x, 50)
for t, x in row2: box(t, x, 27)
for x1, x2 in ((2, 35), (35, 68)):
    ax.annotate("", (x2 - 0.8, 57.5), (x1 + W + 0.8, 57.5), arrowprops=dict(arrowstyle="->", lw=0.9))
ax.annotate("", (83, 42.8), (83, 49.2), arrowprops=dict(arrowstyle="->", lw=0.9))
for x1, x2 in ((68, 35), (35, 2)):
    ax.annotate("", (x2 + W + 0.8, 34.5), (x1 - 0.8, 34.5), arrowprops=dict(arrowstyle="->", lw=0.9))
box("Confidence gate\nact or escalate", 2, 4, fc="#eaf6ec", ec="#2e7d32")
ax.annotate("", (17, 19.8), (17, 26.2), arrowprops=dict(arrowstyle="->", lw=0.9))
ax.add_patch(FancyBboxPatch((40, 4), 58, Hh, boxstyle="round,pad=0.6", fc="#fbf3e6", ec="#9a6a1f", lw=0.8))
ax.text(69, 11.5, "Independent evaluator\nSimPy twin, hidden truth,\n30 paired replications", ha="center", va="center", fontsize=6.3, linespacing=1.15)
ax.annotate("", (39.2, 11.5), (32.8, 11.5), arrowprops=dict(arrowstyle="->", lw=0.9, ls="--"))
fig.savefig(FIG / "fig_architecture.png", dpi=300, bbox_inches="tight"); plt.close(fig)
# network map
N = pd.read_csv(ROOT / "data/processed/network_ref/nodes.csv", index_col=0); E = pd.read_csv(ROOT / "data/processed/network_ref/edges.csv")
fig, ax = plt.subplots(figsize=(3.45, 2.3))
for e in E[E["mode"] != "sea"].itertuples():
    a, b = N.loc[e.src], N.loc[e.dst]; ax.plot([a.lon, b.lon], [a.lat, b.lat], lw=0.15, c="0.7", zorder=1)
sty = {"T3": ("#9ecae1", "o"), "T2": ("#6baed6", "o"), "T1": ("#3182bd", "o"), "PLANT": ("#08519c", "s"), "PORT_EXP": ("#e6550d", "^"),
       "PORT_IMP": ("#fd8d3c", "v"), "WH": ("#31a354", "D"), "DC": ("#74c476", "D"), "MARKET": ("#756bb1", ".")}
for t, (c, m) in sty.items():
    d = N[N.type == t]; ax.scatter(d.lon, d.lat, s=20 if m != "." else 26, c=c, marker=m, label={"T3":"Tier 3","T2":"Tier 2","T1":"Tier 1","PLANT":"Plant","PORT_EXP":"Export port","PORT_IMP":"Import port","WH":"Warehouse","DC":"Distribution centre","MARKET":"Market"}[t], lw=0, zorder=2)
ax.set_xlim(-130, 150); ax.set_ylim(-5, 62); ax.set_xticks([]); ax.set_yticks([])
ax.legend(fontsize=7.5, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.42), markerscale=1.4, handletextpad=0.3, columnspacing=0.8)
fig.savefig(FIG / "fig_network.png", dpi=300, bbox_inches="tight"); plt.close(fig)
