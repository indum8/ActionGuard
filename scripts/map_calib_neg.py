"""Map-check false-alarm calibration on 1000 NOMINAL plans from scenes disjoint from DEV/TEST."""
import sys, json, random
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from actionguard.mapguard import offroad_poses
from eval.pdm_lib import _init
loader = _init()[0]; cb = load_codebook("data/agent_vocab.pkl")
held = set(json.load(open("data/splits/dev.json"))["scene_tokens"]) | set(json.load(open("data/splits/test.json"))["scene_tokens"])
recs = [json.loads(l) for l in open("data/nominal_all_12146.jsonl")]
recs = [r for r in recs if r["scene_token"] not in held and len(decode_tokens(r["action_token_ids"], cb)) >= 10]
random.Random(7).shuffle(recs); recs = recs[:1000]
MS = [-0.25, -0.5, -0.75]; K = {m: [] for m in MS}; miss = 0
for r in recs:
    try: mc = loader.get_from_token(r["scene_token"])
    except Exception: miss += 1; continue
    P = decode_tokens(r["action_token_ids"], cb)[:10][None]
    for m in MS: K[m].append(int(offroad_poses(P, mc, m)[0]))
print(f"calibration nominal plans: {len(K[MS[0]])} (no metric cache: {miss})")
for m in MS: print(f"  margin {m:.2f} m : FA {100*np.mean(np.array(K[m])>0):.1f}%")
json.dump({str(m): K[m] for m in MS}, open("results/map_calib_train1000_neg.json", "w"))
drv = np.array(json.load(open("results/map_calib_train1000_drivable.json"))["drivable"]); clean = drv >= 1
for m in MS: print(f"  margin {m:+.2f} m : FA on CLEAN nominal {100*np.mean(np.array(K[m])[clean]>0):.1f}%")
