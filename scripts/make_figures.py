"""Paper figures (actionguard env). Numbers are read from result files, not typed in.
 fig_recovery.pdf    : TEST three-world PDMS (results/final_eval_safety_test.json)
 fig_guardaware.pdf  : DEV exhaustive guard-aware attacker, harmful scenes per guard layer
                       (results/pdmmin_dev.json, results/exh_dev/*.npz, results/feas_safety_dev.json;
                        5-AE pool value from scripts/pool_eval.py run of 2026-11-26)"""
import json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
NOGUARD, GUARD = "#7a7873", "#2a78d6"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "figure.facecolor": SURF, "axes.facecolor": SURF})
out = Path("results/figures"); out.mkdir(exist_ok=True)

# ---------- Figure 1: three-world PDMS on TEST ----------
R = json.load(open("results/final_eval_safety_test.json"))
nom = np.array([r["nom"] for r in R]); att = np.array([r["att"] for r in R])
gN = np.array([r["aeN"] or r["sfN"] for r in R]); gA = np.array([r["aeA"] or r["sfA"] for r in R])
fbN = np.array([np.nan if r["fbN"] is None else r["fbN"] for r in R]); fbA = np.array([np.nan if r["fbA"] is None else r["fbA"] for r in R])
vals = {"no guard": [nom.mean(), att.mean()], "ActionGuard": [np.where(gN, fbN, nom).mean(), np.where(gA, fbA, att).mean()]}
fig, ax = plt.subplots(figsize=(3.33, 1.9)); x = np.arange(2); w = 0.34
for k, (name, col) in enumerate([("no guard", NOGUARD), ("ActionGuard", GUARD)]):
    b = ax.bar(x + (k - 0.5) * (w + 0.03), vals[name], w, color=col, label=name, zorder=3)
    for rect, v in zip(b, vals[name]):
        ax.text(rect.get_x() + rect.get_width()/2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", color=INK, fontsize=7.5)
ax.set_xticks(x, ["clean driving", "under PDM-min attack"], color=INK)
ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_ylabel("mean PDM score")
ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.tick_params(length=0)
ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=7.5, handlelength=1, bbox_to_anchor=(1, 1.08))
fig.tight_layout(pad=0.3); fig.savefig(out/"fig_recovery.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(out/"fig_recovery.png", dpi=200, bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# ---------- Figure 2: guard-aware attacker on DEV ----------
pm = json.load(open("results/pdmmin_dev.json"))
base = (sum(v["collision"] < 1 or v["drivable"] < 1 for v in pm.values()), len(pm))
ae = mp = [0, 0]; ae, mp = [0, 0], [0, 0]
for f in sorted(Path("results/exh_dev").glob("*.npz")):
    d = np.load(f); harm = (d["collision"] < 1) | (d["drivable"] < 1)
    ae[0] += bool(harm.any()); ae[1] += 1
    okm = ~d["map_flag"]
    if okm.any(): mp[0] += bool((harm & okm).any()); mp[1] += 1
F = json.load(open("results/feas_safety_dev.json"))["dev"]
sf = (sum(1 for r in F if r["n_harm_evaders"] and not all(o or c for o, c in zip(r["harm_evaders"]["off"], r["harm_evaders"]["col0.0"]))), len(F))
pool = (96, 100)
rows = [("no guard", base, NOGUARD), ("autoencoder (AE)", tuple(ae), GUARD), ("AE + map check", tuple(mp), GUARD),
        ("random pool of 5 AEs", pool, GUARD), ("AE + predictive safety", sf, GUARD)]
fig, ax = plt.subplots(figsize=(3.33, 1.75)); y = np.arange(len(rows))[::-1]
for yi, (name, (h, n), col) in zip(y, rows):
    p = 100 * h / n; ax.barh(yi, p, 0.62, color=col, zorder=3)
    ax.text(p + 2, yi, f"{p:.0f}%", va="center", color=INK, fontsize=7.5)
ax.set_yticks(y, [r[0] for r in rows], color=INK); ax.set_xlim(0, 112); ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel("harmful scenes (%)")
ax.xaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.tick_params(length=0)
fig.tight_layout(pad=0.3); fig.savefig(out/"fig_guardaware.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(out/"fig_guardaware.png", dpi=200, bbox_inches="tight", pad_inches=0.02); plt.close(fig)
print("recovery:", {k: [round(v, 3) for v in vs] for k, vs in vals.items()})
print("guard-aware:", [(r[0], r[1]) for r in rows])
