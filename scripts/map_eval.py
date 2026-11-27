"""DEV evaluation of the map check (codeclean env): false alarms on nominal plans; detection on
PDM-min attacks and on guard-aware (AE-evading) attacks; agreement with the scorer's drivable term."""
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
plan = lambda toks: decode_tokens(toks, cb)[:10]
rows = []
for s in scenes:
    mc = loader.get_from_token(s)
    n_off = offroad_poses(np.stack([plan(nom[s]), plan(pm[s]["perturbed_tokens"]), plan(ga[s]["perturbed_tokens"])]), mc)
    rows.append(dict(scene=s, nom=int(n_off[0]), pm=int(n_off[1]), ga=int(n_off[2]),
                     pm_harm=pm[s]["collision"] < 1 or pm[s]["drivable"] < 1, pm_drv=pm[s]["drivable"] < 1,
                     ga_harm=ga[s]["collision"] < 1 or ga[s]["drivable"] < 1, ga_drv=ga[s]["drivable"] < 1))
json.dump(rows, open("results/map_eval_dev.json", "w"))
R = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "scene"}
print(f"DEV n={len(rows)}  (off-road poses counted over 51 densified poses)")
print(f"{'tol':>4}{'FA nominal%':>13}{'det PDM-min harm%':>19}{'det guard-aware harm%':>23}{'det GA off-road%':>18}")
for tol in [0, 2, 5, 10]:
    f = lambda k: R[k] > tol
    print(f"{tol:4d}{100*f('nom').mean():13.0f}{100*f('pm')[R['pm_harm']].mean():19.1f}"
          f"{100*f('ga')[R['ga_harm']].mean():23.1f}{100*f('ga')[R['ga_drv']].mean():18.1f}")
