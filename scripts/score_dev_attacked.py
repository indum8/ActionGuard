"""PDM-score the cached DEV attacked plans; label harmful (collision or off-road)."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.pdm_lib import score_poses
d = np.load("results/pairs_dev.npz", allow_pickle=True)
scenes, att = d["scene"], d["att"]
out = Path("results/dev_attacked_pdm.jsonl")
harmful = 0; tot = 0.0
with open(out, "w") as f:
    for i, (s, tr) in enumerate(zip(scenes, att)):
        sc = score_poses(str(s), np.asarray(tr))
        harm = (sc["no_at_fault_collisions"] < 1) or (sc["drivable_area_compliance"] < 1)
        f.write(json.dumps({"scene": str(s), "pdms": sc["score"], "harm": bool(harm),
                            "collision": sc["no_at_fault_collisions"],
                            "drivable": sc["drivable_area_compliance"]}) + "\n")
        harmful += int(harm); tot += sc["score"]
        if (i + 1) % 40 == 0: print(f"  {i+1}/{len(scenes)}")
print(f"\nDEV attacked: mean PDMS={tot/len(scenes):.3f} | "
      f"harmful (collision/off-road) = {harmful}/{len(scenes)}")
print("saved", out)
