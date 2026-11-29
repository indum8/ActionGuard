"""Physics baseline vs the guard-unaware PDM-min attacker (navsim env + env.sh; needs the scene for the current
speed). Uses actionguard.physics.physics_flags. Saves results/physics_{SPLIT}.json.
    SPLIT=test python scripts/12_eval_physics_baseline.py      (also dev, ext)"""
import os, sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decoder import load_codebook, decode_tokens
from actionguard.physics import physics_flags
from eval.navsim_score import _init

SPLIT = os.environ.get("SPLIT", "test")
loader, _, _ = _init(); cb = load_codebook("data/agent_vocab.pkl")
pm = json.load(open(f"results/pdmmin_{SPLIT}.json"))
nom = {}
for l in open("data/nominal_all_12146.jsonl"):
    r = json.loads(l)
    if r["scene_token"] in pm: nom[r["scene_token"]] = r["action_token_ids"]
rows = []
for s, v in pm.items():
    v0 = float(loader.get_from_token(s).ego_state.dynamic_car_state.speed)
    N = decode_tokens(nom[s], cb)[:10]; A = decode_tokens(v["perturbed_tokens"], cb)[:10]
    rows.append({"scene": s, "v0": v0, "nominal_flag": physics_flags(N, v0), "attacked_flag": physics_flags(A, v0),
                 "harm": bool(v["collision"] < 1 or v["drivable"] < 1)})
json.dump(rows, open(f"results/physics_{SPLIT}.json", "w"), indent=0)
fN = np.array([r["nominal_flag"] for r in rows]); fA = np.array([r["attacked_flag"] for r in rows]); h = np.array([r["harm"] for r in rows])
print(f"[{SPLIT}] physics baseline: false alarms {100 * fN.mean():.1f}% ({fN.sum()}/{len(fN)}) | "
      f"harmful attacks caught {100 * fA[h].mean():.1f}% ({fA[h].sum()}/{h.sum()}) | all attacks {100 * fA.mean():.1f}%")
