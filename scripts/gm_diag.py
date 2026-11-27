"""Why do 33 attacks that pass the map check still go off-road per the scorer?"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from actionguard.mapguard import offroad_poses
from eval.pdm_lib import _init
loader = _init()[0]; cb = load_codebook("data/agent_vocab.pkl")
g = json.load(open("results/guardmap_dev.json"))
bad = [s for s in g if g[s]["drivable"] < 1]
r = []
for s in bad:
    P = decode_tokens(g[s]["perturbed_tokens"], cb)[:10][None]; mc = loader.get_from_token(s)
    r.append([int(offroad_poses(P, mc, m)[0]) for m in (0.3, 0.0, -0.5, -1.0)])
r = np.array(r)
print(f"{len(bad)} scorer-off-road attacks that passed map check (margin 0.3)")
for j, m in enumerate((0.3, 0.0, -0.5, -1.0)):
    print(f"  footprint margin {m:+.1f} m -> plan itself leaves drivable area in {int((r[:,j]>0).sum())}/{len(bad)}")
print("  mean chosen-flip position:", np.mean([g[s]["position"] for s in bad]).round(1), "| drift m:", np.mean([g[s]["metrics"]["drift"] for s in bad]).round(1))
