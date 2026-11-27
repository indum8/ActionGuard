"""DEV: combined guard (AE OR map) on nominal plans (false alarms) and PDM-min attacks (detection)."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from actionguard.guard import traj_to_vector
from actionguard.ae_jax_np import MLPAEDetector
from actionguard.mapguard import map_flags
from eval.pdm_lib import _init
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "dev"; MARGIN = 0.3
loader = _init()[0]; ae = MLPAEDetector.load("results/ae_mlp.npz"); cb = load_codebook("data/agent_vocab.pkl")
scenes = json.load(open(f"data/splits/{SPLIT}.json"))["scene_tokens"]; want = set(scenes)
nom = {}
for l in open("data/nominal_all_12146.jsonl"):
    r = json.loads(l)
    if r["scene_token"] in want: nom[r["scene_token"]] = r["action_token_ids"]
pm = json.load(open(f"results/pdmmin_{SPLIT}.json"))
A, Mp = [], []
for s in scenes:
    mc = loader.get_from_token(s)
    P = np.stack([decode_tokens(nom[s], cb)[:10], decode_tokens(pm[s]["perturbed_tokens"], cb)[:10]])
    A.append(ae.is_attack(np.stack([traj_to_vector(p) for p in P]))); Mp.append(map_flags(P, mc, margin=MARGIN))
A, Mp = np.array(A), np.array(Mp); C = A | Mp
h = np.array([pm[s]["collision"] < 1 or pm[s]["drivable"] < 1 for s in scenes])
print(f"[{SPLIT}] n={len(scenes)}  {'':10}{'FA nominal%':>12}{'det PDM-min harm%':>19}")
for name, X in [("AE", A), ("map", Mp), ("AE OR map", C)]:
    print(f"{'':16}{name:10}{100*X[:,0].mean():12.1f}{100*X[h,1].mean():19.1f}")
