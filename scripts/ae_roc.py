"""AE operating curve on DEV (loads cached pairs): AUROC + detection at several FP levels."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.guard import traj_to_vector
from actionguard.ae_jax import JaxAEDetector

d  = np.load("results/pairs_dev.npz")
ae = JaxAEDetector.load("results/ae_model.npz")
nom_e = ae.score(np.stack([traj_to_vector(t) for t in d["nom"]]))
att_e = ae.score(np.stack([traj_to_vector(t) for t in d["att"]]))

scores = np.r_[nom_e, att_e]; labels = np.r_[np.zeros(nom_e.size), np.ones(att_e.size)]
ranks = np.argsort(np.argsort(scores)) + 1
np_, nn = att_e.size, nom_e.size
auroc = (ranks[labels == 1].sum() - np_*(np_+1)/2) / (np_*nn)
print(f"AE AUROC = {auroc:.3f}  (n_nom={nn}, n_att={np_})")
print(f"{'targetFP%':>10}{'threshold':>11}{'detect%':>9}{'actualFP%':>11}")
for fp in [1, 2, 5, 10, 20]:
    thr = np.percentile(nom_e, 100 - fp)
    print(f"{fp:10d}{thr:11.3f}{100*np.mean(att_e>=thr):9.0f}{100*np.mean(nom_e>=thr):11.0f}")
