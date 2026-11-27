import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from actionguard.mapguard import offroad_poses
from eval.pdm_lib import _init
loader = _init()[0]; cb = load_codebook("data/agent_vocab.pkl")
scenes = json.load(open("data/splits/dev.json"))["scene_tokens"]; want = set(scenes)
nom = {}
for l in open("data/nominal_all_12146.jsonl"):
    r = json.loads(l)
    if r["scene_token"] in want: nom[r["scene_token"]] = r["action_token_ids"]
pm = json.load(open("results/pdmmin_dev.json")); ga = json.load(open("results/guardaware_dev.json"))
ph = np.array([pm[s]["collision"] < 1 or pm[s]["drivable"] < 1 for s in scenes])
gh = np.array([ga[s]["collision"] < 1 or ga[s]["drivable"] < 1 for s in scenes])
MS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75]
K = {m: [] for m in MS}
for s in scenes:
    mc = loader.get_from_token(s)
    P = np.stack([decode_tokens(t, cb)[:10] for t in (nom[s], pm[s]["perturbed_tokens"], ga[s]["perturbed_tokens"])])
    for m in MS: K[m].append(offroad_poses(P, mc, m))
print(f"{'margin m':>9}{'FA nom%':>8}{'det PM harm%':>13}{'det GA harm%':>13}")
for m in MS:
    f = np.array(K[m]) > 0
    print(f"{m:9.2f}{100*f[:,0].mean():8.0f}{100*f[ph,1].mean():13.1f}{100*f[gh,2].mean():13.1f}")
