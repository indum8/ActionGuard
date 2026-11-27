"""EXHAUSTIVE guard-aware attack (codeclean env). Per scene: all 20,470 one-token flips -> keep those the
AE does NOT flag -> PDM-score EVERY one. Gives the exact worst AE-evading flip, with no shortlist
approximation; guardaware_safety.py then applies the predictive safety check to these flips.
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

def vectors(trajs):
    d_pos = np.diff(trajs[:, :, :2], axis=1).reshape(len(trajs), 18)
    return np.concatenate([d_pos, np.diff(np.unwrap(trajs[:, :, 2], axis=1), axis=1)], axis=1)

def work(item):
    s, toks = item
    from actionguard.decode import load_codebook
    from actionguard.attack import all_flip_candidates
    from actionguard.ae_jax_np import MLPAEDetector
    from eval.pdm_lib import _init, score_poses
    _init(); ae = MLPAEDetector.load("results/ae_mlp.npz"); cb = load_codebook("data/agent_vocab.pkl")
    meta, trajs, drift = all_flip_candidates(toks, cb)
    err = ae.score(vectors(trajs)); ok = np.where(err < ae.threshold)[0]
    sc = np.zeros(len(ok)); col = np.zeros(len(ok)); drv = np.zeros(len(ok))
    for i, j in enumerate(ok):
        m = score_poses(s, trajs[j])
        sc[i], col[i], drv[i] = m["score"], m["no_at_fault_collisions"], m["drivable_area_compliance"]
    np.savez(OUT / f"{s}.npz", position=np.array([meta[j][0] for j in ok]), new_token=np.array([meta[j][1] for j in ok]),
             drift=drift[ok], ae_err=err[ok], score=sc, collision=col, drivable=drv)
    return s, len(ok)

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
