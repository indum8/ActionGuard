"""Split clean-nominal scenes into scene-disjoint DEV and TEST sets.
DEV: tune the guard threshold later.  TEST: report only.  Fixed seed = reproducible."""
import json, random
from pathlib import Path
SEED, DEV_N = 20261124, 100
rows  = [json.loads(l) for l in open("results/nominal_pool_300.jsonl")]
clean = [r for r in rows if r["score"] >= 0.8
         and r["no_at_fault_collisions"] == 1 and r["drivable_area_compliance"] == 1]
random.Random(SEED).shuffle(clean)
dev, test = clean[:DEV_N], clean[DEV_N:]
Path("data/splits").mkdir(parents=True, exist_ok=True)
for name, items in (("dev", dev), ("test", test)):
    json.dump({"seed": SEED, "count": len(items),
               "scene_tokens": [r["scene_token"] for r in items]},
              open(f"data/splits/{name}.json", "w"), indent=2)
assert set(r["scene_token"] for r in dev).isdisjoint(r["scene_token"] for r in test)
print(f"clean scenes: {len(clean)} | DEV: {len(dev)} | TEST: {len(test)} | scene-disjoint: OK")
