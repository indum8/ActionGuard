"""PDM-min step 2 (autovla_codeclean env + env.sh): PDM-score every shortlisted flip, in parallel.
Saves ALL candidate scores (so later attacks/analyses need no re-scoring) and the PDM-min
(lowest-score) flip per scene. SPLIT=test|dev, WORKERS=24.
  results/pdmmin_allscores_{SPLIT}.json : {scene: [ {position,new_token,perturbed_tokens,drift,<all PDM metrics>} ]}
  results/pdmmin_{SPLIT}.json           : {scene: {score,position,new_token,perturbed_tokens,collision,drivable,metrics}}"""
import os, sys, json
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SPLIT = os.environ.get("SPLIT", "test")
WORKERS = int(os.environ.get("WORKERS", "24"))
TAG = os.environ.get("TAG", "pdmmin")    # pdmmin | guardaware
if TAG == "pdmmin":
    SHORT = "results/pdmmin_shortlist.json" if SPLIT == "test" else f"results/pdmmin_shortlist_{SPLIT}.json"
else:
    SHORT = f"results/{TAG}_shortlist_{SPLIT}.json"

def _num(d):
    return {k: float(v) for k, v in d.items() if isinstance(v, (int, float, np.integer, np.floating))}

def work(item):
    from actionguard.decode import load_codebook, decode_tokens
    from eval.pdm_lib import score_poses
    s, cands = item
    cb = load_codebook("data/agent_vocab.pkl")
    rows = []
    for c in cands:
        m = _num(score_poses(s, decode_tokens(c["perturbed_tokens"], cb)[:10]))
        rows.append({**c, **m})
    return s, rows

if __name__ == "__main__":
    short = {k: v for k, v in json.load(open(SHORT)).items() if v}   # skip scenes with no candidates
    allsc, best = {}, {}
    with Pool(WORKERS) as pool:
        for i, (s, rows) in enumerate(pool.imap_unordered(work, short.items())):
            allsc[s] = rows
            b = min(rows, key=lambda r: r["score"])          # first lowest, as in the original
            best[s] = {"score": b["score"], "position": b["position"], "new_token": b["new_token"],
                       "perturbed_tokens": b["perturbed_tokens"],
                       "collision": b["no_at_fault_collisions"], "drivable": b["drivable_area_compliance"],
                       "metrics": {k: v for k, v in b.items() if k not in ("perturbed_tokens",)}}
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(short)}  running mean={np.mean([v['score'] for v in best.values()]):.3f}", flush=True)
    json.dump(allsc, open(f"results/{TAG}_allscores_{SPLIT}.json", "w"))
    json.dump(best, open(f"results/{TAG}_{SPLIT}.json", "w"))
    sc = np.array([v["score"] for v in best.values()])
    harm = sum(v["collision"] < 1 or v["drivable"] < 1 for v in best.values())
    print(f"\n[{SPLIT}] {TAG} mean PDMS={sc.mean():.3f}  harmful={harm}/{len(best)}")
