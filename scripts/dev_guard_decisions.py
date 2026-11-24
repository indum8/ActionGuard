"""AE decisions + Minimal-Risk-Maneuver fallback for DEV (actionguard env; no navsim)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.guard import traj_to_vector
from actionguard.ae_jax import JaxAEDetector

DT, THR, A_BRAKE = 0.5, 0.254, 3.0   # comfortable deceleration (m/s^2)
def fallback(traj, n=10):
    p  = np.asarray(traj)[:10, :2]
    v0 = np.median(np.linalg.norm(np.diff(p, axis=0), axis=1)) / DT   # attack-invariant speed
    t_stop = v0 / A_BRAKE
    d = np.array([ (v0*t - 0.5*A_BRAKE*t**2) if t < t_stop else v0**2/(2*A_BRAKE)
                   for t in DT*np.arange(1, n+1) ])
    return np.stack([d, np.zeros(n), np.zeros(n)], axis=1)            # brake-to-stop, straight

d = np.load("results/pairs_dev.npz", allow_pickle=True)
scenes = [str(s) for s in d["scene"]]
ae = JaxAEDetector.load("results/ae_model.npz")
att_e = ae.score(np.stack([traj_to_vector(t) for t in d["att"]]))
nom_e = ae.score(np.stack([traj_to_vector(t) for t in d["nom"]]))
fb = np.stack([fallback(t) for t in d["nom"]])
np.savez("results/dev_decisions.npz", scene=np.array(scenes),
         det_att=(att_e >= THR), det_nom=(nom_e >= THR), fallback=fb, thr=THR)
print(f"detected attacked : {int((att_e>=THR).sum())}/{len(scenes)}")
print(f"false alarms (nom): {int((nom_e>=THR).sum())}/{len(scenes)}")
print("saved results/dev_decisions.npz (MRM fallback)")
