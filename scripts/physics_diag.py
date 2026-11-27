"""Are the PDM-min attacked plans physically feasible? Nominal vs PDM-min attacked plans. SPLIT=dev|test"""
import os, sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from actionguard.rules import PhysicsRule
from actionguard.guard import _kinematics

cb = load_codebook("data/agent_vocab.pkl")
SPLIT = os.environ.get("SPLIT", "dev")
pm = json.load(open(f"results/pdmmin_{SPLIT}.json"))
pool = {json.loads(l)["scene_token"]: json.loads(l)["tokens"] for l in open("results/nominal_pool_300.jsonl")}
scenes = list(pm)
NOM = [np.asarray(decode_tokens(pool[s], cb))[:10] for s in scenes]
ATT = [np.asarray(decode_tokens(pm[s]["perturbed_tokens"], cb))[:10] for s in scenes]

phys = PhysicsRule()
def peaks(T):
    a = np.array([phys.diagnostics(t)["a_total_max"] for t in T])
    v = np.array([phys.diagnostics(t)["speed_max"]   for t in T])
    return a, v
na, nv = peaks(NOM); aa, av = peaks(ATT)
print(f"{SPLIT.upper()} PDM-min (n={len(scenes)})  friction ceiling mu*g = {phys.a_max:.2f} m/s^2   v_max = {phys.v_max} m/s")
print(f"peak |a|  nominal : median={np.median(na):.2f} max={na.max():.2f}")
print(f"peak |a|  attacked: median={np.median(aa):.2f} max={aa.max():.2f}")
print(f"peak v    attacked: max={av.max():.2f}")
print(f"attacked plans flagged by physics (|a| > mu*g or v > v_max): "
      f"{int(((aa > phys.a_max) | (av > phys.v_max)).sum())}/{len(aa)}")

def maxjump(T): return np.array([_kinematics(t)[4].max() for t in T])  # per-step position jump
nj, aj = maxjump(NOM), maxjump(ATT)
print(f"\nmax step-jump (m):  nominal  median={np.median(nj):.2f} max={nj.max():.2f}")
print(f"                    attacked median={np.median(aj):.2f} max={aj.max():.2f}")
print(f"attacked plans above the largest nominal jump: {int((aj > nj.max()).sum())}/{len(aj)}")

harm = np.array([pm[s]["collision"] < 1 or pm[s]["drivable"] < 1 for s in scenes])
rule_att = np.array([phys.is_attack(t) for t in ATT]); rule_nom = np.array([phys.is_attack(t) for t in NOM])
print(f"\nphysics rule (friction OR overspeed): false alarms on nominal {100*rule_nom.mean():.1f}% | "
      f"detection on harmful attacks {100*rule_att[harm].mean():.1f}% ({int(rule_att[harm].sum())}/{int(harm.sum())})")
