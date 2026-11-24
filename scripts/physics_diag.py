"""Confirm: are the attacked plans physically feasible? (loads cached DEV pairs)"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.rules import PhysicsRule
d = np.load("results/pairs_dev.npz")
phys = PhysicsRule()
def peaks(T):
    a = np.array([phys.diagnostics(t)["a_total_max"] for t in T])
    v = np.array([phys.diagnostics(t)["speed_max"]   for t in T])
    return a, v
na, nv = peaks(d["nom"]); aa, av = peaks(d["att"])
print(f"friction ceiling mu*g = {phys.a_max:.2f} m/s^2   v_max = {phys.v_max} m/s")
print(f"peak |a|  nominal : median={np.median(na):.2f} max={na.max():.2f}")
print(f"peak |a|  attacked: median={np.median(aa):.2f} max={aa.max():.2f}")
print(f"peak v    attacked: max={av.max():.2f}")
print(f"attacked plans exceeding mu*g : {(aa>phys.a_max).sum()}/{len(aa)}  "
      f"(=> physics is blind to the rest)")

# --- smoothness / discontinuity check (max per-step position jump) ---
import numpy as np
from actionguard.guard import _kinematics
def maxjump(T): return np.array([_kinematics(t)[4].max() for t in T])  # jump array
d = np.load("results/pairs_dev.npz")
nj, aj = maxjump(d["nom"]), maxjump(d["att"])
print(f"\nmax step-jump (m):  nominal  median={np.median(nj):.2f} max={nj.max():.2f}")
print(f"                    attacked median={np.median(aj):.2f} max={aj.max():.2f}")
print("=> if attacked ~ nominal, a smoothness rule also catches ~0% here")
