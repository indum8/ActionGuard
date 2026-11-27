import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from actionguard.guard import traj_to_vector
from actionguard.ae_jax import JaxAEDetector
THR = 0.254
cb = load_codebook("data/agent_vocab.pkl"); ae = JaxAEDetector.load("results/ae_model.npz")
d = json.load(open("results/pdmmin_test.json"))
vecs, harm = [], []
for s, v in d.items():
    vecs.append(traj_to_vector(decode_tokens(v["perturbed_tokens"], cb)[:10]))
    harm.append(v["collision"] < 1 or v["drivable"] < 1)
e = ae.score(np.stack(vecs)); harm = np.array(harm); det = e >= THR
print(f"PDM-min attacks (n={len(d)}, thr={THR})")
print(f"  detection (all)     : {100*np.mean(det):.1f}%")
print(f"  detection (harmful) : {100*np.mean(det[harm]):.1f}%  ({int(harm.sum())} harmful)")
