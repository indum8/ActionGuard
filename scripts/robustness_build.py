"""Build nominal + 4 attack trajectories and AE flags for N scenes (actionguard env)."""
import os, sys, json, random
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from actionguard.attack import all_attacks, ATTACK_TYPES
from actionguard.guard import traj_to_vector
from actionguard.ae_jax import JaxAEDetector

N=int(os.environ.get("N","100")); SEED=int(os.environ.get("SEED","20261124")); THR=float(os.environ.get("THR","0.254"))
cb=load_codebook("data/agent_vocab.pkl")
rng=np.load("results/comp_ranges.npz"); cmin,cmax=rng["cmin"],rng["cmax"]
ae=JaxAEDetector.load("results/ae_model.npz")
recs=[json.loads(l) for l in open("data/nominal_all_12146.jsonl")]
random.Random(SEED).shuffle(recs); recs=recs[:N]
flag=lambda T: bool(ae.score(traj_to_vector(T)[None])[0]>=THR)
scenes=[]; nom=[]; det_nom=[]; atk={k:[] for k in ATTACK_TYPES}; det={k:[] for k in ATTACK_TYPES}
for i,r in enumerate(recs):
    toks=r["action_token_ids"]; scenes.append(r["scene_token"])
    Nt=decode_tokens(toks,cb)[:10]; nom.append(Nt); det_nom.append(flag(Nt))
    a=all_attacks(toks,cb,cmin,cmax)
    for k in ATTACK_TYPES:
        P=np.asarray(a[k]["trajectory"])[:10]; atk[k].append(P); det[k].append(flag(P))
    if (i+1)%20==0: print(f"  {i+1}/{N}")
save={"scene":np.array(scenes),"nom":np.stack(nom),"det_nom":np.array(det_nom),"thr":THR}
for k in ATTACK_TYPES: save[f"atk_{k}"]=np.stack(atk[k]); save[f"det_{k}"]=np.array(det[k])
np.savez("results/robust_pilot.npz", **save)
print("saved results/robust_pilot.npz")
