"""Score nominal (un-attacked) trajectories for a seeded pool of scenes.
Reports mean PDMS + how many scenes have a clean/successful nominal plan,
and writes per-scene results (used next to build DEV/TEST splits). POOL_N=300 is the pool the splits come from."""
import os, sys, json, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decoder import load_codebook, decode_tokens
from eval.navsim_score import score_poses

N    = int(os.environ.get("POOL_N", "300"))
SEED = int(os.environ.get("POOL_SEED", "20261124"))
cb   = load_codebook("data/agent_vocab.pkl")
recs = [json.loads(l) for l in open("data/nominal_all_12146.jsonl")]
random.Random(SEED).shuffle(recs)
pool = recs[:N]
OUT  = Path("results") / f"nominal_pool_{N}.jsonl"

n = succ = 0; tot = 0.0
with open(OUT, "w") as f:
    for r in pool:
        s = score_poses(r["scene_token"], decode_tokens(r["action_token_ids"], cb))
        clean = s["score"] >= 0.8 and s["no_at_fault_collisions"] == 1 and s["drivable_area_compliance"] == 1
        f.write(json.dumps({"scene_token": r["scene_token"], "tokens": r["action_token_ids"], **s}) + "\n")
        n += 1; tot += s["score"]; succ += int(clean)
        if n % 20 == 0: print(f"  {n}/{N} mean={tot/n:.3f}")
print(f"\npool {n}: mean nominal PDMS={tot/n:.3f} | clean/successful={succ}/{n}")
print("wrote", OUT)
