"""AE on DEV: nominal vs strongest-attack reconstruction error, detection & false-alarm."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from actionguard.attack import strongest_one_token_attack
from actionguard.guard import traj_to_vector
from actionguard.ae_jax import JaxAEDetector

cb  = load_codebook("data/agent_vocab.pkl")
det = JaxAEDetector.load("results/ae_model.npz")
dev = json.load(open("data/splits/dev.json"))["scene_tokens"]
pool = {json.loads(l)["scene_token"]: json.loads(l) for l in open("results/nominal_pool_300.jsonl")}

nom_vecs, att_vecs = [], []
for i, sid in enumerate(dev):
    toks = pool[sid]["tokens"]
    nom_vecs.append(traj_to_vector(decode_tokens(toks, cb)))
    att_vecs.append(traj_to_vector(strongest_one_token_attack(toks, cb)["trajectory"]))
    if (i + 1) % 40 == 0: print(f"  {i+1}/{len(dev)}")

nom_err = det.score(np.stack(nom_vecs))
att_err = det.score(np.stack(att_vecs))
thr = det.threshold
print(f"\nDEV AE reconstruction error (n={len(dev)}), threshold={thr:.4f}")
print(f"  nominal : median={np.median(nom_err):.4f}  p95={np.percentile(nom_err,95):.4f}")
print(f"  attacked: median={np.median(att_err):.4f}  p05={np.percentile(att_err,5):.4f}")
print(f"\n  detection (attacked flagged) : {(att_err>=thr).mean()*100:.0f}%")
print(f"  false alarm (nominal flagged): {(nom_err>=thr).mean()*100:.0f}%")
