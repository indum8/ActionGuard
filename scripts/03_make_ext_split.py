"""EXT split: 1000 more held-out navtest scenes for the guard-unaware evaluation (navsim env + env.sh).
Scenes are drawn (seed 20261127) from navtest outside DEV and TEST; AutoVLA's nominal plan is PDM-scored and,
as for DEV/TEST, only clean scenes are kept (PDMS >= 0.8, no at-fault collision, on the drivable area).
The EXT autoencoder is then trained without these scenes (06_build_ae_trainset.py EXCLUDE=dev,test,ext).
Writes data/splits/ext.json and results/nominal_ext.jsonl.  Usage: WORKERS=24 python scripts/03_make_ext_split.py"""
import os, sys, json, random
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
SEED, N_EXT, N_DRAW = 20261127, 1000, 1150
W = int(os.environ.get("WORKERS", "24"))

def work(r):
    from actionguard.decoder import load_codebook, decode_tokens
    from eval.navsim_score import score_poses
    cb = load_codebook("data/agent_vocab.pkl")
    s = score_poses(r["scene_token"], decode_tokens(r["action_token_ids"], cb)[:10])
    return {"scene_token": r["scene_token"], **{k: float(v) for k, v in s.items()}}

if __name__ == "__main__":
    from actionguard.decoder import load_codebook, decode_tokens
    cb = load_codebook("data/agent_vocab.pkl")
    held = set(json.load(open("data/splits/dev.json"))["scene_tokens"]) | set(json.load(open("data/splits/test.json"))["scene_tokens"])
    recs = [json.loads(l) for l in open("data/nominal_all_12146.jsonl")]
    pool = [r for r in recs if r["scene_token"] not in held and len(decode_tokens(r["action_token_ids"], cb)) >= 10]
    random.Random(SEED).shuffle(pool)
    with Pool(W) as p:
        scored = p.map(work, pool[:N_DRAW])
    clean = [r for r in scored if r["score"] >= 0.8 and r["no_at_fault_collisions"] == 1 and r["drivable_area_compliance"] == 1]
    ext = clean[:N_EXT]
    assert len(ext) == N_EXT, f"only {len(clean)} clean scenes in the draw"
    with open("results/nominal_ext.jsonl", "w") as f:
        for r in scored: f.write(json.dumps(r) + "\n")
    json.dump({"seed": SEED, "count": len(ext), "scene_tokens": [r["scene_token"] for r in ext]},
              open("data/splits/ext.json", "w"), indent=2)
    assert not ({r["scene_token"] for r in ext} & held)
    print(f"drew {len(scored)}, clean {len(clean)} ({100 * len(clean) / len(scored):.1f}%), EXT = first {len(ext)} clean "
          f"| disjoint from DEV/TEST: OK -> data/splits/ext.json")
