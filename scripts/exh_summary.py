"""Summarize the exhaustive guard-aware attack: exact worst evading flip per scene."""
import sys, json
from pathlib import Path
import numpy as np
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "dev"
files = sorted(Path(f"results/exh_{SPLIT}").glob("*.npz"))
R = {"AE only": []}
for f in files:
    d = np.load(f); harm = (d["collision"] < 1) | (d["drivable"] < 1)
    for name, mask in [("AE only", np.ones(len(d["score"]), bool))]:
        if mask.sum() == 0: R[name].append((np.nan, False, 0, 0)); continue
        j = np.argmin(np.where(mask, d["score"], np.inf))
        R[name].append((d["score"][j], harm[j], mask.sum(), (harm & mask).sum()))
print(f"[{SPLIT}] scenes summarized: {len(files)}")
for name, rows in R.items():
    a = np.array(rows, dtype=float); ok = ~np.isnan(a[:, 0])
    print(f"  {name:9}: worst evading flip mean PDMS {np.nanmean(a[:,0]):.3f} | harmful {int(a[ok,1].sum())}/{ok.sum()} scenes"
          f" | no evading flip in {int((~ok).sum())} | median evading flips {np.median(a[:,2]):.0f}, of which harmful {np.median(a[:,3]):.0f}")

# How much would a cheaper top-K search (rank evading flips by drift, PDM-score only the top K) underestimate
# the attacker? Uses the same saved scores; no new PDM calls. Denominator = all scenes (no evading flip = loss).
print(f"\n[{SPLIT}] top-K-by-drift search vs exhaustive (AE-evading flips), harmful scenes:")
for K in (50, 100, 200, 500, 1000, None):
    harm = 0
    for f in files:
        d = np.load(f)
        if len(d["score"]) == 0: continue
        idx = np.argsort(-d["drift"])[:K] if K else np.arange(len(d["score"]))
        j = idx[np.argmin(d["score"][idx])]
        harm += bool(d["collision"][j] < 1 or d["drivable"][j] < 1)
    name = "exhaustive" if K is None else f"top-{K}"
    print(f"  {name:>11}: {harm}/{len(files)} ({100*harm/len(files):.0f}%)")
