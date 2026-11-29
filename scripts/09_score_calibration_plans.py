"""PDM-score the 1000 calibration nominal plans (scenes outside DEV/TEST; same selection as 10_calibrate_safety_check.py).
Saves results/cal1000_pdm.npy: [score, no_at_fault_collisions, drivable_area_compliance, ttc]. Run BEFORE
10_calibrate_safety_check.py, which uses it to measure false alarms only on plans the scorer itself rates safe."""
import sys, json, random
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
def work(r):
    from actionguard.decoder import load_codebook, decode_tokens
    from eval.navsim_score import score_poses
    cb = load_codebook("data/agent_vocab.pkl"); m = score_poses(r["scene_token"], decode_tokens(r["action_token_ids"], cb)[:10])
    return [float(m[k]) for k in ("score", "no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound")]
if __name__ == "__main__":
    from actionguard.decoder import load_codebook, decode_tokens
    cb = load_codebook("data/agent_vocab.pkl")
    dev = set(json.load(open("data/splits/dev.json"))["scene_tokens"]); test = set(json.load(open("data/splits/test.json"))["scene_tokens"])
    recs = [json.loads(l) for l in open("data/nominal_all_12146.jsonl")]
    cal = [r for r in recs if r["scene_token"] not in dev | test and len(decode_tokens(r["action_token_ids"], cb)) >= 10]
    random.Random(7).shuffle(cal); cal = cal[:1000]
    with Pool(10) as p: S = np.array(p.map(work, cal))
    np.save("results/cal1000_pdm.npy", S)
    safe = (S[:, 1] == 1) & (S[:, 2] == 1)
    print(f"calibration nominal: {len(S)} | scorer-safe (no collision, on-road): {safe.sum()} | scorer-unsafe: {(~safe).sum()}")
    print("saved results/cal1000_pdm.npy")
