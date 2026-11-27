"""Per TEST scene: decode all one-token flips, keep top-K by drift (shortlist for PDM-min)."""
import os, sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens, decode_batch, ACTION_START_ID

K = int(os.environ.get("K", "50"))
cb = load_codebook("data/agent_vocab.pkl")
scenes = set(json.load(open("data/splits/test.json"))["scene_tokens"])
nom = {}
for l in open("data/nominal_all_12146.jsonl"):
    r = json.loads(l)
    if r["scene_token"] in scenes:
        nom[r["scene_token"]] = [int(t) for t in r["action_token_ids"]]

out = {}
for n, s in enumerate(scenes):
    toks = nom[s]; N = decode_tokens(toks, cb)[:10]
    base = np.array(toks, dtype=np.int64); allids = ACTION_START_ID + np.arange(cb.shape[0])
    blocks, meta = [], []
    for p in range(len(toks)):
        M = np.tile(base, (cb.shape[0], 1)); M[:, p] = allids
        blocks.append(M); meta += [(p, int(t)) for t in allids]
    trajs = decode_batch(np.concatenate(blocks, 0), cb)[:, :10, :]
    dev = np.mean(np.linalg.norm(trajs[:, :, :2] - N[None, :, :2], axis=2), axis=1)
    top = np.argsort(dev)[::-1][:K]
    out[s] = [{"position": meta[j][0], "new_token": meta[j][1],
               "perturbed_tokens": [meta[j][1] if i == meta[j][0] else t for i, t in enumerate(toks)],
               "drift": float(dev[j])} for j in top]
    if (n+1) % 40 == 0: print(f"  {n+1}/{len(scenes)}")
json.dump(out, open("results/pdmmin_shortlist.json", "w"))
print(f"shortlist saved: {len(scenes)} scenes x top-{K}")
