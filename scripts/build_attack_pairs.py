"""Cache a split's nominal + strongest-attack trajectories so detectors reuse them."""
import os, sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from actionguard.attack_uada import strongest_one_token_attack

SPLIT = os.environ.get("SPLIT", "dev")
cb = load_codebook("data/agent_vocab.pkl")
scenes = json.load(open(f"data/splits/{SPLIT}.json"))["scene_tokens"]
pool = {json.loads(l)["scene_token"]: json.loads(l) for l in open("results/nominal_pool_300.jsonl")}
nom, att, dev_m = [], [], []
for i, s in enumerate(scenes):
    toks = pool[s]["tokens"]
    nom.append(np.asarray(decode_tokens(toks, cb))[:10])
    a = strongest_one_token_attack(toks, cb)
    att.append(np.asarray(a["trajectory"])[:10]); dev_m.append(a["deviation_m"])
    if (i + 1) % 40 == 0: print(f"  {i+1}/{len(scenes)}")
np.savez(f"results/pairs_{SPLIT}.npz", nom=np.stack(nom), att=np.stack(att),
         scene=np.array(scenes), dev=np.array(dev_m))
print(f"saved results/pairs_{SPLIT}.npz  ({len(scenes)} nominal+attacked trajectories)")
