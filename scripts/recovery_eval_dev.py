"""Three-world PDMS on DEV from precomputed decisions (codeclean env; no jax)."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.pdm_lib import score_poses

dec = np.load("results/dev_decisions.npz", allow_pickle=True)
scenes = [str(s) for s in dec["scene"]]
det_att, det_nom, fb_traj = dec["det_att"], dec["det_nom"], dec["fallback"]
att_pdms = {json.loads(l)["scene"]: json.loads(l)["pdms"] for l in open("results/dev_attacked_pdm.jsonl")}
nom_pdms = {json.loads(l)["scene_token"]: json.loads(l)["score"] for l in open("results/nominal_pool_300.jsonl")}

fb = np.empty(len(scenes))
for i, s in enumerate(scenes):
    fb[i] = score_poses(s, np.asarray(fb_traj[i]))["score"]
    if (i + 1) % 40 == 0: print(f"  fb {i+1}/{len(scenes)}")
nom = np.array([nom_pdms[s] for s in scenes]); att = np.array([att_pdms[s] for s in scenes])
att_guard = np.where(det_att, fb, att); nom_guard = np.where(det_nom, fb, nom)
print(f"\nDEV three-world PDMS (thr={float(dec['thr']):.3f}, ~2% FP)")
print(f"  nominal          : {nom.mean():.3f}")
print(f"  nominal + guard  : {nom_guard.mean():.3f}   (false-alarm cost)")
print(f"  attacked         : {att.mean():.3f}")
print(f"  attacked + guard : {att_guard.mean():.3f}   (RECOVERY)")
print(f"  fallback alone   : {fbv_mean if False else fb.mean():.3f}")
