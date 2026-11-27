"""Full guard on DEV: AE + physics (friction circle, overspeed), per-layer & combined."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from actionguard.attack_uada import strongest_one_token_attack
from actionguard.guard import traj_to_vector
from actionguard.ae_jax import JaxAEDetector
from actionguard.rules import PhysicsRule

cb   = load_codebook("data/agent_vocab.pkl")
ae   = JaxAEDetector.load("results/ae_model.npz")
phys = PhysicsRule(mu=1.0, g=9.81, v_max=36.0)
dev  = json.load(open("data/splits/dev.json"))["scene_tokens"]
pool = {json.loads(l)["scene_token"]: json.loads(l) for l in open("results/nominal_pool_300.jsonl")}

def layers(trajs):
    V  = np.stack([traj_to_vector(t) for t in trajs])
    ae_f = ae.score(V) >= ae.threshold
    fr = np.array([phys.friction(t)  for t in trajs])
    ov = np.array([phys.overspeed(t) for t in trajs])
    return ae_f, fr, ov

nom_t, att_t = [], []
for i, sid in enumerate(dev):
    toks = pool[sid]["tokens"]
    nom_t.append(decode_tokens(toks, cb))
    att_t.append(strongest_one_token_attack(toks, cb)["trajectory"])
    if (i + 1) % 40 == 0: print(f"  {i+1}/{len(dev)}")

na, nf, nv = layers(nom_t)
aa, af, av = layers(att_t)
r = lambda x: 100 * np.mean(x)
print(f"\nDEV guard (n={len(dev)})   a_max={phys.a_max:.2f} m/s^2")
print(f"{'layer':16}{'detect%':>9}{'falsealarm%':>13}")
for name, a, n in [("AE",aa,na),("friction",af,nf),("overspeed",av,nv)]:
    print(f"{name:16}{r(a):9.0f}{r(n):13.0f}")
print(f"{'COMBINED':16}{r(aa|af|av):9.0f}{r(na|nf|nv):13.0f}")
