"""Strongest one-token UADA (positions 0-9) detection over N scenes (AE only)."""
import os, sys, json, random
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from actionguard.attack_uada import fast_uada_attack
from actionguard.guard import traj_to_vector
from actionguard.ae_jax import JaxAEDetector
N=int(os.environ.get("N","1000")); SEED=int(os.environ.get("SEED","20261124")); THR=float(os.environ.get("THR","0.254"))
cb=load_codebook("data/agent_vocab.pkl"); ae=JaxAEDetector.load("results/ae_model.npz")
recs=[json.loads(l) for l in open("data/nominal_all_12146.jsonl")]
random.Random(SEED).shuffle(recs); recs=recs[:N]
nom_v, att_v = [], []
for i,r in enumerate(recs):
    toks=r["action_token_ids"]
    nom_v.append(traj_to_vector(decode_tokens(toks,cb)[:10]))
    att_v.append(traj_to_vector(fast_uada_attack(toks,cb)["trajectory"]))
    if (i+1)%200==0: print(f"  {i+1}/{N}")
nom_e=ae.score(np.stack(nom_v)); att_e=ae.score(np.stack(att_v))
print(f"\nUADA one-token (positions 0-9) detection over {N} scenes, thr={THR}")
print(f"  detection   (attack flagged) : {100*np.mean(att_e>=THR):.1f}%")
print(f"  false alarm (nominal flagged): {100*np.mean(nom_e>=THR):.1f}%")
