"""Cross AE detection with harm: does the AE catch the attacks that actually hurt?"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.guard import traj_to_vector
from actionguard.ae_jax import JaxAEDetector

d = np.load("results/pairs_dev.npz", allow_pickle=True)
scenes = [str(s) for s in d["scene"]]
hm = {json.loads(l)["scene"]: json.loads(l)["harm"] for l in open("results/dev_attacked_pdm.jsonl")}
harm = np.array([hm[s] for s in scenes])
ae = JaxAEDetector.load("results/ae_model.npz")
att_e = ae.score(np.stack([traj_to_vector(t) for t in d["att"]]))
nom_e = ae.score(np.stack([traj_to_vector(t) for t in d["nom"]]))

print(f"harmful attacks: {harm.sum()}/{len(harm)}")
print(f"{'FP%':>5}{'thr':>8}{'det(harmful)%':>15}{'det(benign)%':>14}{'missed&harmful':>16}")
for fp in [1, 2, 5, 10]:
    thr = np.percentile(nom_e, 100 - fp); det = att_e >= thr
    dh = 100*np.mean(det[harm]); db = 100*np.mean(det[~harm])
    print(f"{fp:5d}{thr:8.3f}{dh:15.0f}{db:14.0f}{int(((~det)&harm).sum()):16d}")
