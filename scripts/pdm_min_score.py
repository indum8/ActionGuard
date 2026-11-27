"""PDM-score each scene's shortlist; keep the flip with the LOWEST PDMS = PDM-min attack."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from eval.pdm_lib import score_poses

cb = load_codebook("data/agent_vocab.pkl")
short = json.load(open("results/pdmmin_shortlist.json"))
out = {}
for i, (s, cands) in enumerate(short.items()):
    best = None
    for c in cands:
        traj = decode_tokens(c["perturbed_tokens"], cb)[:10]
        sc = score_poses(s, traj)
        if best is None or sc["score"] < best["score"]:
            best = {"score": sc["score"], "position": c["position"], "new_token": c["new_token"],
                    "perturbed_tokens": c["perturbed_tokens"],
                    "collision": sc["no_at_fault_collisions"], "drivable": sc["drivable_area_compliance"]}
    out[s] = best
    if (i+1) % 20 == 0: print(f"  {i+1}/{len(short)}  running mean={np.mean([v['score'] for v in out.values()]):.3f}")
json.dump(out, open("results/pdmmin_test.json", "w"))
sc = [v["score"] for v in out.values()]
print(f"\nPDM-min mean PDMS={np.mean(sc):.3f}  (UADA was 0.228)")
print(f"harmful (collision/off-road): {sum(v['collision']<1 or v['drivable']<1 for v in out.values())}/{len(out)}")
