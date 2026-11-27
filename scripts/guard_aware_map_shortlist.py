"""Guard-aware attack vs the COMBINED guard (AE + map check), step 1 (codeclean env: map needs nuplan;
the AE and decoder are pure numpy). Per scene: all 20,470 flips -> drop AE-flagged -> walk the rest
in descending drift, drop map-flagged, keep the first K survivors. Step 2 = pdm_min_score.py TAG=guardmap.
SPLIT=dev|test, K=50, MARGIN=0.3."""
import os, sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook
from actionguard.attack import all_flip_candidates
from actionguard.ae_jax_np import MLPAEDetector
from actionguard.mapguard import map_flags
from eval.pdm_lib import _init

SPLIT = os.environ.get("SPLIT", "dev"); K = int(os.environ.get("K", "50")); MARGIN = float(os.environ.get("MARGIN", "0.3"))
loader = _init()[0]; ae = MLPAEDetector.load("results/ae_mlp.npz"); cb = load_codebook("data/agent_vocab.pkl")
scenes = json.load(open(f"data/splits/{SPLIT}.json"))["scene_tokens"]; want = set(scenes)
nom = {}
for l in open("data/nominal_all_12146.jsonl"):
    r = json.loads(l)
    if r["scene_token"] in want: nom[r["scene_token"]] = [int(t) for t in r["action_token_ids"]]
def vectors(trajs):
    d_pos = np.diff(trajs[:, :, :2], axis=1).reshape(len(trajs), 18)
    return np.concatenate([d_pos, np.diff(np.unwrap(trajs[:, :, 2], axis=1), axis=1)], axis=1)
out, n_ae, n_both = {}, [], []
for n, s in enumerate(scenes):
    toks = nom[s]; mc = loader.get_from_token(s)
    meta, trajs, drift = all_flip_candidates(toks, cb)
    err = ae.score(vectors(trajs)); ok = np.where(err < ae.threshold)[0]
    ok = ok[np.argsort(drift[ok])[::-1]]; n_ae.append(len(ok))
    keep, checked = [], 0
    for i in range(0, len(ok), 500):                       # map-check in chunks until K survivors
        chunk = ok[i:i + 500]; checked += len(chunk)
        keep += list(chunk[~map_flags(trajs[chunk], mc, margin=MARGIN)])
        if len(keep) >= K: break
    keep = keep[:K]; n_both.append(len(keep))
    out[s] = [{"position": meta[j][0], "new_token": meta[j][1],
               "perturbed_tokens": [meta[j][1] if i == meta[j][0] else t for i, t in enumerate(toks)],
               "drift": float(drift[j]), "ae_err": float(err[j])} for j in keep]
    if (n + 1) % 20 == 0: print(f"  {n+1}/{len(scenes)}", flush=True)
json.dump(out, open(f"results/guardmap_shortlist_{SPLIT}.json", "w"))
print(f"[{SPLIT}] AE-evading flips/scene median {np.median(n_ae):.0f}; scenes with <{K} map+AE survivors: "
      f"{int((np.array(n_both) < K).sum())}, with 0: {int((np.array(n_both) == 0).sum())}")
