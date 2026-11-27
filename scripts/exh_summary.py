"""Summarize the exhaustive guard-aware attack: exact worst evading flip per scene."""
import sys, json
from pathlib import Path
import numpy as np
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "dev"
files = sorted(Path(f"results/exh_{SPLIT}").glob("*.npz"))
R = {"AE only": [], "AE + map": []}
for f in files:
    d = np.load(f); harm = (d["collision"] < 1) | (d["drivable"] < 1)
    for name, mask in [("AE only", np.ones(len(d["score"]), bool)), ("AE + map", ~d["map_flag"])]:
        if mask.sum() == 0: R[name].append((np.nan, False, 0, 0)); continue
        j = np.argmin(np.where(mask, d["score"], np.inf))
        R[name].append((d["score"][j], harm[j], mask.sum(), (harm & mask).sum()))
print(f"[{SPLIT}] scenes summarized: {len(files)}")
for name, rows in R.items():
    a = np.array(rows, dtype=float); ok = ~np.isnan(a[:, 0])
    print(f"  {name:9}: worst evading flip mean PDMS {np.nanmean(a[:,0]):.3f} | harmful {int(a[ok,1].sum())}/{ok.sum()} scenes"
          f" | no evading flip in {int((~ok).sum())} | median evading flips {np.median(a[:,2]):.0f}, of which harmful {np.median(a[:,3]):.0f}")
