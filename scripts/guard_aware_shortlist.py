"""Guard-aware attack, step 1 (actionguard env): the attacker KNOWS the detector.
Per scene: decode all 20,470 one-token flips, drop every flip the AE flags (err >= threshold),
keep the top-K remaining flips by drift. Step 2 = scripts/pdm_min_score.py with TAG=guardaware
(PDM-scores them, keeps the lowest), i.e. the most harmful attack that EVADES the guard.
SPLIT=dev|test, K=50, AE=results/ae_mlp.npz."""
import os, sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook
from actionguard.attack import all_flip_candidates
from actionguard.ae_jax import MLPAEDetector

SPLIT = os.environ.get("SPLIT", "dev"); K = int(os.environ.get("K", "50"))
ae = MLPAEDetector.load(os.environ.get("AE", "results/ae_mlp.npz"))
cb = load_codebook("data/agent_vocab.pkl")
scenes = json.load(open(f"data/splits/{SPLIT}.json"))["scene_tokens"]; want = set(scenes)
nom = {}
for l in open("data/nominal_all_12146.jsonl"):
    r = json.loads(l)
    if r["scene_token"] in want: nom[r["scene_token"]] = [int(t) for t in r["action_token_ids"]]

def vectors(trajs):                       # batched guard.traj_to_vector: (C,10,3) -> (C,27)
    d_pos = np.diff(trajs[:, :, :2], axis=1).reshape(len(trajs), 18)
    d_head = np.diff(np.unwrap(trajs[:, :, 2], axis=1), axis=1)
    return np.concatenate([d_pos, d_head], axis=1)

out, n_evade = {}, []
for n, s in enumerate(scenes):
    toks = nom[s]
    meta, trajs, drift = all_flip_candidates(toks, cb)
    err = ae.score(vectors(trajs)); ok = np.where(err < ae.threshold)[0]
    n_evade.append(len(ok))
    top = ok[np.argsort(drift[ok])[::-1][:K]]
    out[s] = [{"position": meta[j][0], "new_token": meta[j][1],
               "perturbed_tokens": [meta[j][1] if i == meta[j][0] else t for i, t in enumerate(toks)],
               "drift": float(drift[j]), "ae_err": float(err[j])} for j in top]
    if (n + 1) % 20 == 0: print(f"  {n+1}/{len(scenes)}", flush=True)
json.dump(out, open(f"results/guardaware_shortlist_{SPLIT}.json", "w"))
ne = np.array(n_evade)
print(f"[{SPLIT}] flips that evade the AE per scene: median {np.median(ne):.0f} of {len(drift)} "
      f"({100*np.median(ne)/len(drift):.0f}%), min {ne.min()}, max {ne.max()}")
print(f"saved results/guardaware_shortlist_{SPLIT}.json (top-{K} evading flips by drift)")
