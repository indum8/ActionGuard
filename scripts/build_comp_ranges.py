"""Per-coordinate (x,y,heading) ranges over all nominal points — for UADA normalization."""
import json
import numpy as np
pts = [np.asarray(json.loads(l)["trajectory"], dtype=float)[:10]
       for l in open("data/nominal_all_12146.jsonl")]
P = np.concatenate(pts, axis=0)
np.savez("results/comp_ranges.npz", cmin=P.min(0), cmax=P.max(0))
print("coord (x,y,heading) min:", P.min(0).round(3))
print("coord (x,y,heading) max:", P.max(0).round(3))
print("saved results/comp_ranges.npz")
