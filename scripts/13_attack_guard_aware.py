"""EXHAUSTIVE guard-aware attack (codeclean env). Per scene: all 20,470 one-token flips -> keep those the
AE does NOT flag (actionguard.attack.evading_flips) -> PDM-score EVERY one. Gives the exact worst AE-evading flip, with no shortlist
approximation; 14_eval_guard_aware_safety.py then applies the predictive safety check to these flips.
Saves results/exh_{SPLIT}/{scene}.npz (position, new_token, drift, ae_err, score, collision, drivable).
(Files from the original run also hold a map_flag field from an earlier plan-level map check; unused.)
Resumable (skips scenes already saved). SPLIT=dev|test, WORKERS=44."""
import os, sys, json
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
SPLIT = os.environ.get("SPLIT", "dev"); WORKERS = int(os.environ.get("WORKERS", "44"))
OUT = Path(f"results/exh_{SPLIT}"); OUT.mkdir(exist_ok=True)

def work(item):
    s, toks = item
    from actionguard.decoder import load_codebook
    from actionguard.attack import evading_flips
    from actionguard.autoencoder_numpy import MLPAEDetector
    from eval.navsim_score import _init, score_poses
    _init(); ae = MLPAEDetector.load("results/ae_mlp.npz"); cb = load_codebook("data/agent_vocab.pkl")
    meta, trajs, drift, err = evading_flips(toks, cb, ae)      # same flips as guard_aware_attack, but all
    sc = np.zeros(len(meta)); col = np.zeros(len(meta)); drv = np.zeros(len(meta))   # scores are kept
    for i, traj in enumerate(trajs):
        m = score_poses(s, traj)
        sc[i], col[i], drv[i] = m["score"], m["no_at_fault_collisions"], m["drivable_area_compliance"]
    np.savez(OUT / f"{s}.npz", position=np.array([p for p, _ in meta]), new_token=np.array([t for _, t in meta]),
             drift=drift, ae_err=err, score=sc, collision=col, drivable=drv)
    return s, len(meta)

if __name__ == "__main__":
    scenes = json.load(open(f"data/splits/{SPLIT}.json"))["scene_tokens"]; want = set(scenes)
    nom = {}
    for l in open("data/nominal_all_12146.jsonl"):
        r = json.loads(l)
        if r["scene_token"] in want: nom[r["scene_token"]] = [int(t) for t in r["action_token_ids"]]
    todo = [(s, nom[s]) for s in scenes if not (OUT / f"{s}.npz").exists()]
    print(f"[{SPLIT}] {len(todo)} scenes to do ({len(scenes)-len(todo)} already saved)", flush=True)
    with Pool(WORKERS) as p:
        for i, (s, n) in enumerate(p.imap_unordered(work, todo)):
            print(f"  {i+1}/{len(todo)} {s} scored {n} evading flips", flush=True)
    print("done")
