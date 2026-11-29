"""PDM-min step 1 (actionguard env): per scene of a split, the top-K one-token flips by drift.
SPLIT=test|dev (default test), K=50. Uses actionguard.attack.shortlist_by_drift
(verified identical to the original TEST shortlist, scripts/verify_attack_module.py)."""
import os, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decoder import load_codebook
from actionguard.attack import shortlist_by_drift

SPLIT = os.environ.get("SPLIT", "test")
K = int(os.environ.get("K", "50"))
OUT = "results/pdmmin_shortlist.json" if SPLIT == "test" else f"results/pdmmin_shortlist_{SPLIT}.json"

cb = load_codebook("data/agent_vocab.pkl")
scenes = json.load(open(f"data/splits/{SPLIT}.json"))["scene_tokens"]
want = set(scenes)
nom = {}
for l in open("data/nominal_all_12146.jsonl"):
    r = json.loads(l)
    if r["scene_token"] in want:
        nom[r["scene_token"]] = [int(t) for t in r["action_token_ids"]]

out = {}
for n, s in enumerate(scenes):
    out[s] = shortlist_by_drift(nom[s], cb, k=K)
    if (n + 1) % 20 == 0:
        print(f"  {n+1}/{len(scenes)}", flush=True)
json.dump(out, open(OUT, "w"))
print(f"[{SPLIT}] shortlist saved: {len(out)} scenes x top-{K} -> {OUT}")
