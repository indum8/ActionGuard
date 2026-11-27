import sys, json, random
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
def work(r):
    from actionguard.decode import load_codebook, decode_tokens
    from eval.pdm_lib import score_poses
    cb = load_codebook("data/agent_vocab.pkl"); m = score_poses(r["scene_token"], decode_tokens(r["action_token_ids"], cb)[:10])
    return [float(m[k]) for k in ("score", "no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound")]
if __name__ == "__main__":
    from actionguard.decode import load_codebook, decode_tokens
    cb = load_codebook("data/agent_vocab.pkl")
    dev = set(json.load(open("data/splits/dev.json"))["scene_tokens"]); test = set(json.load(open("data/splits/test.json"))["scene_tokens"])
    recs = [json.loads(l) for l in open("data/nominal_all_12146.jsonl")]
    cal = [r for r in recs if r["scene_token"] not in dev | test and len(decode_tokens(r["action_token_ids"], cb)) >= 10]
    random.Random(7).shuffle(cal); cal = cal[:1000]
    with Pool(10) as p: S = np.array(p.map(work, cal))
    np.save("results/cal1000_pdm.npy", S)
    F = json.load(open("results/feas_safety_dev.json"))["cal"]
    safe = (S[:, 1] == 1) & (S[:, 2] == 1)
    print(f"calibration nominal: {len(S)} | scorer-safe (no collision, on-road): {safe.sum()} | scorer-unsafe: {(~safe).sum()}")
    for b in ("0.0", "0.5", "1.0"):
        f = np.array([c["off"][0] or c["col" + b][0] for c in F])
        print(f"  buffer {b}: FA on scorer-SAFE plans {100*f[safe].mean():.1f}% | catches scorer-UNSAFE nominal {100*f[~safe].mean():.1f}%")
