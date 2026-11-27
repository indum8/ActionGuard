"""Split the 1000 calibration nominal plans by the scorer's own drivable term: map-check flags on
plans that really leave the drivable area are victim failures, not false alarms."""
import sys, json, random
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
def work(r):
    from actionguard.decode import load_codebook, decode_tokens
    from eval.pdm_lib import score_poses
    cb = load_codebook("data/agent_vocab.pkl")
    m = score_poses(r["scene_token"], decode_tokens(r["action_token_ids"], cb)[:10])
    return float(m["drivable_area_compliance"]), float(m["no_at_fault_collisions"])
if __name__ == "__main__":
    from actionguard.decode import load_codebook, decode_tokens
    cb = load_codebook("data/agent_vocab.pkl")
    held = set(json.load(open("data/splits/dev.json"))["scene_tokens"]) | set(json.load(open("data/splits/test.json"))["scene_tokens"])
    recs = [json.loads(l) for l in open("data/nominal_all_12146.jsonl")]
    recs = [r for r in recs if r["scene_token"] not in held and len(decode_tokens(r["action_token_ids"], cb)) >= 10]
    random.Random(7).shuffle(recs); recs = recs[:1000]          # same 1000 as map_calib.py
    with Pool(24) as p: sc = p.map(work, recs)
    drv = np.array([d for d, _ in sc]); clean = drv >= 1
    K = json.load(open("results/map_calib_train1000.json"))
    print(f"calib nominal: {len(recs)} | scorer says off-road (drivable<1): {(~clean).sum()}")
    print(f"{'margin':>7}{'FA on clean nominal%':>22}{'flags on truly off-road nominal%':>34}")
    for m, v in K.items():
        f = np.array(v) > 0
        print(f"{float(m):7.2f}{100*f[clean].mean():22.1f}{100*f[~clean].mean():34.1f}")
    json.dump({"drivable": drv.tolist()}, open("results/map_calib_train1000_drivable.json", "w"))
