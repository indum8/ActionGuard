"""AE catch-rate vs UADA + TMA{left,right,stop} over N random scenes (no PDM)."""
import os, sys, json, random
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from actionguard.attack import all_attacks, ATTACK_TYPES
from actionguard.guard import traj_to_vector
from actionguard.ae_jax import JaxAEDetector

N    = int(os.environ.get("N", "100"))
SEED = int(os.environ.get("SEED", "20261124"))
THR  = float(os.environ.get("THR", "0.254"))
cb = load_codebook("data/agent_vocab.pkl")
rng = np.load("results/comp_ranges.npz"); cmin, cmax = rng["cmin"], rng["cmax"]
ae = JaxAEDetector.load("results/ae_model.npz")
recs = [json.loads(l) for l in open("data/nominal_all_12146.jsonl")]
random.Random(SEED).shuffle(recs); recs = recs[:N]

vecs = {k: [] for k in ["nominal"] + ATTACK_TYPES}
for i, r in enumerate(recs):
    toks = r["action_token_ids"]
    vecs["nominal"].append(traj_to_vector(decode_tokens(toks, cb)[:10]))
    a = all_attacks(toks, cb, cmin, cmax)
    for k in ATTACK_TYPES:
        vecs[k].append(traj_to_vector(a[k]["trajectory"]))
    if (i + 1) % 20 == 0: print(f"  {i+1}/{N}")

print(f"\nRobustness pilot: AE catch-rate (n={N}, thr={THR})")
print(f"{'set':12}{'caught %':>10}")
for k in ["nominal"] + ATTACK_TYPES:
    e = ae.score(np.stack(vecs[k]))
    print(f"{k:12}{100*np.mean(e >= THR):10.1f}   {'(false alarm)' if k=='nominal' else '(detection)'}")
