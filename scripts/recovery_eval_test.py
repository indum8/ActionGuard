"""Final TEST three-world PDMS + detection-on-harmful (codeclean env; no jax)."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.pdm_lib import score_poses

dec = np.load("results/test_decisions.npz", allow_pickle=True)
scenes = [str(s) for s in dec["scene"]]
det_att, det_nom, fb_traj = dec["det_att"], dec["det_nom"], dec["fallback"]
th = {json.loads(l)["scene_token"]: json.loads(l) for l in open("results/threat_test.jsonl")}
nom = np.array([th[s]["nominal"]["score"]  for s in scenes])
att = np.array([th[s]["attacked"]["score"] for s in scenes])
harm = np.array([(th[s]["attacked"]["no_at_fault_collisions"] < 1) or
                 (th[s]["attacked"]["drivable_area_compliance"] < 1) for s in scenes])
fb = np.empty(len(scenes))
for i, s in enumerate(scenes):
    fb[i] = score_poses(s, np.asarray(fb_traj[i]))["score"]
    if (i + 1) % 50 == 0: print(f"  fb {i+1}/{len(scenes)}")
att_guard = np.where(det_att, fb, att); nom_guard = np.where(det_nom, fb, nom)
print(f"\n=== TEST three-world PDMS (n={len(scenes)}, thr={float(dec['thr']):.3f}, HELD-OUT) ===")
print(f"  nominal          : {nom.mean():.3f}")
print(f"  nominal + guard  : {nom_guard.mean():.3f}   (false-alarm cost)")
print(f"  attacked         : {att.mean():.3f}")
print(f"  attacked + guard : {att_guard.mean():.3f}   (RECOVERY)")
print(f"  fallback alone   : {fb.mean():.3f}")
print(f"\n  harmful attacks      : {int(harm.sum())}/{len(harm)}")
print(f"  detection on harmful : {100*np.mean(det_att[harm]):.0f}%")
print(f"  false-alarm rate     : {100*np.mean(det_nom):.1f}%")
