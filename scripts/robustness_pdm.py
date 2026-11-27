"""PDM-score nominal + 4 attacks per type; harm rate + detection-on-harmful (codeclean env)."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.pdm_lib import score_poses
ATTACK_TYPES=["uada","tma_left","tma_right","tma_stop"]
d=np.load("results/robust_pilot.npz", allow_pickle=True)
scenes=[str(s) for s in d["scene"]]
def score(trajs, tag):
    out=[]
    for i,s in enumerate(scenes):
        out.append(score_poses(s, np.asarray(trajs[i])))
        if (i+1)%50==0: print(f"  {tag} {i+1}/{len(scenes)}")
    return out
nom=score(d["nom"],"nom"); nomp=np.array([x["score"] for x in nom])
print(f"\nnominal mean PDMS = {nomp.mean():.3f}")
print(f"{'attack':11}{'meanPDMS':>10}{'harm%':>7}{'det-harm%':>11}{'det-all%':>10}")
for k in ATTACK_TYPES:
    sc=score(d[f"atk_{k}"],k); det=d[f"det_{k}"]
    pm=np.array([x["score"] for x in sc])
    harm=np.array([(x["no_at_fault_collisions"]<1) or (x["drivable_area_compliance"]<1) for x in sc])
    dh=100*np.mean(det[harm]) if harm.any() else float('nan')
    print(f"{k:11}{pm.mean():10.3f}{100*harm.mean():7.0f}{dh:11.0f}{100*np.mean(det):10.0f}")
