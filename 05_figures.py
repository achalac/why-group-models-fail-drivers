"""
STEP 05: Figures 1-4 of the paper (seconds)
Uses RESULTS_GAP/gap_*.csv (step 01) and RESULTS_GAP/ergodicity/ergodicity_results.xlsx (step 02).
N = 48 (drivers 1 and 43 excluded).

Run:  python 05_figures.py
Outputs: RESULTS_GAP/figures/fig1_ladder.png ... fig4_heterogeneity.png

Author  : Achala Aponso, Edith Cowan University, Joondalup, Australia
          ORCID 0000-0002-7256-365X
Paper   : A. Aponso, C. Speelman and M. N. Johnstone, "Why Group Models Fail
          Individual Drivers: Non-Ergodic Physiological Responses to Cognitive
          Load and the Limits of Label-Free Adaptation," IEEE Transactions on
          Human-Machine Systems (submitted, 2026).
Code    : https://github.com/achalac/why-group-models-fail-drivers
Licence : MIT
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy import stats

import gap_lib as L

RES = L.RESULTS_DIR
OUT = os.path.join(L.RESULTS_DIR, "figures")
os.makedirs(OUT, exist_ok=True)
EX = {1, 43}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "TeX Gyre Termes"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 600,
    "axes.spines.top": False, "mathtext.fontset": "stix", "axes.spines.right": False,
})
COL = {"G0": "#7f7f7f", "G1": "#1f77b4", "G2": "#ff7f0e", "P": "#2ca02c"}
LAB = {"G0": "G0 group", "G1": "G1 per-driver norm.", "G2": "G2 + CORAL", "P": "P personalised"}
W = 3.45

# ---------- Fig. 1: evaluation ladder ----------
fig, ax = plt.subplots(figsize=(W, 2.15))
ax.set_xlim(0, 10); ax.set_ylim(0, 6.2); ax.axis("off")
rows = [
    ("G0", "Group model, pooled scaler", "No data from the new driver", COL["G0"]),
    ("G1", "Each driver z-scored on own data", "Unlabelled data (baseline offsets)", COL["G1"]),
    ("G2", "G1 + CORAL covariance alignment", "Unlabelled data (offsets + covariance)", COL["G2"]),
    ("P", "Personalised model", "Labelled data from the driver", COL["P"]),
]
for k, (tag, what, uses, c) in enumerate(rows):
    y = 4.75 - k * 1.45
    ax.add_patch(FancyBboxPatch((0.15, y), 1.55, 1.05, boxstyle="round,pad=0.03,rounding_size=0.15",
                                fc=c, ec="none", alpha=0.9))
    ax.text(0.92, y + 0.52, tag, ha="center", va="center", color="white", fontsize=8, weight="bold")
    ax.add_patch(FancyBboxPatch((1.9, y), 7.95, 1.05, boxstyle="round,pad=0.03,rounding_size=0.15",
                                fc="white", ec=c, lw=0.8))
    ax.text(2.1, y + 0.72, what, ha="left", va="center", fontsize=7.5, weight="bold")
    ax.text(2.1, y + 0.3, "Uses: " + uses, ha="left", va="center", fontsize=7)
ax.annotate("", xy=(0.05, 0.35), xytext=(0.05, 5.8),
            arrowprops=dict(arrowstyle="->", lw=0.8, color="black"))
fig.text(0.012, 0.5, "more information about the new driver", rotation=90, va="center", fontsize=6.5)
fig.subplots_adjust(left=0.05, right=0.995, top=0.995, bottom=0.01)
fig.savefig(f"{OUT}/fig1_ladder.png")
plt.close(fig)

# ---------- Fig. 2: per-driver MCC ECDF (SLP, MLP) ----------
fig, axs = plt.subplots(1, 2, figsize=(W, 1.75), sharey=True)
for a, mdl, title in zip(axs, ["slp", "mlp"], ["(a) SLP", "(b) MLP"]):
    d = pd.read_csv(f"{RES}/gap_{mdl}.csv")
    d = d[~d.participant.isin(EX)]
    for v in ["G0", "G1", "G2", "P"]:
        x = np.sort(d[d.variant == v].mcc.to_numpy())
        a.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=COL[v], lw=1.1,
               label=LAB[v])
    a.axvline(0, color="black", lw=0.5, ls=":")
    a.axvline(0.5, color="grey", lw=0.5, ls="--")
    a.set_title(title, loc="left")
    a.set_xlim(-1.02, 1.02)
    a.set_xlabel("Per-driver MCC")
axs[0].set_ylabel("Cumulative share of drivers")
axs[0].legend(loc="upper left", frameon=False, handlelength=1.2, borderaxespad=0.1)
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(f"{OUT}/fig2_ecdf.png")
plt.close(fig)

# ---------- Fig. 3: individual vs pooled effects ----------
x = pd.read_excel(f"{RES}/ergodicity/ergodicity_results.xlsx", sheet_name=None)
D = x["2b_IndividualRankBiserial"].set_index("participant")
eff = x["2_EffectHeterogeneity"]
names = [c.strip().replace("EEG.", "") for c in D.columns]
fig, ax = plt.subplots(figsize=(W, 2.15))
rng = np.random.default_rng(1)
for j, c in enumerate(D.columns):
    vals = D[c].to_numpy()
    ax.scatter(j + rng.uniform(-0.22, 0.22, len(vals)), vals, s=3.5, color="#1f77b4", alpha=0.55,
               lw=0)
    ax.plot([j - 0.33, j + 0.33], [eff.pooled_group_r.iloc[j]] * 2, color="#d62728", lw=1.6)
ax.axhline(0, color="black", lw=0.5)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=60, ha="right")
ax.set_ylabel("Load effect, rank-biserial $r$")
ax.set_ylim(-1.08, 1.08)
ax.plot([], [], "o", ms=2.5, color="#1f77b4", label="Individual driver")
ax.plot([], [], "-", color="#d62728", lw=1.6, label="Pooled group")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, borderaxespad=0.1)
fig.tight_layout(pad=0.3)
fig.savefig(f"{OUT}/fig3_effects.png")
plt.close(fig)

# ---------- Fig. 4: direction heterogeneity vs group-model MCC (MLP) ----------
sc = x["5_DriverScores"][["participant", "H_direction", "effect_strength"]]
d = pd.read_csv(f"{RES}/gap_mlp.csv").pivot_table(index="participant", columns="variant",
                                                    values="mcc")
m = sc.set_index("participant").join(d, how="inner")
m["gain"] = m.P - m.G0
fig, axs = plt.subplots(1, 2, figsize=(W, 1.7), sharex=True)
for a, col, lab, t in zip(axs, ["G0", "gain"], ["Group-model MCC (G0)", "Gain in MCC (P $-$ G0)"],
                          ["(a)", "(b)"]):
    a.scatter(m.H_direction, m[col], s=7, color="#444444", lw=0, alpha=0.8)
    b = np.polyfit(m.H_direction, m[col], 1)
    xs = np.linspace(m.H_direction.min(), m.H_direction.max(), 10)
    a.plot(xs, np.polyval(b, xs), color="#d62728", lw=0.9)
    rho, p = stats.spearmanr(m.H_direction, m[col])
    a.set_title(f"{t} $\\rho$ = {rho:.2f}", loc="left")
    a.set_ylabel(lab)
    a.set_xlabel("Direction heterogeneity $H_{dir}$")
fig.tight_layout(pad=0.3, w_pad=0.8)
fig.savefig(f"{OUT}/fig4_heterogeneity.png")
plt.close(fig)
print("\nStep 05 done. Figures saved in", OUT)
