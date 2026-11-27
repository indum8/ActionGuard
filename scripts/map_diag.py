import sys, json
from pathlib import Path
import numpy as np, shapely.vectorized
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from actionguard import mapguard as M
from eval.pdm_lib import _init
loader = _init()[0]; cb = load_codebook("data/agent_vocab.pkl")
scenes = json.load(open("data/splits/dev.json"))["scene_tokens"]; want = set(scenes)
nom = {}
for l in open("data/nominal_all_12146.jsonl"):
    r = json.loads(l)
    if r["scene_token"] in want: nom[r["scene_token"]] = r["action_token_ids"]
pm = json.load(open("results/pdmmin_dev.json")); ga = json.load(open("results/guardaware_dev.json"))
def center_off(plans, mc):
    dam = mc.drivable_area_map; geoms = [dam._geometries[i] for i in dam.get_indices_of_map_type(M.DRIVABLE)]
    F = M._footprints(plans, mc.ego_state.rear_axle); c = F.mean(axis=2).reshape(-1, 2)
    ins = np.zeros(len(c), bool)
    for g in geoms: ins |= shapely.vectorized.contains(g, c[:, 0], c[:, 1])
    return (~ins.reshape(F.shape[:2])).sum(1)
R = []
for s in scenes:
    mc = loader.get_from_token(s)
    P = np.stack([decode_tokens(t, cb)[:10] for t in (nom[s], pm[s]["perturbed_tokens"], ga[s]["perturbed_tokens"])])
    R.append((center_off(P, mc), M.offroad_poses(P, mc),
              pm[s]["collision"] < 1 or pm[s]["drivable"] < 1, ga[s]["collision"] < 1 or ga[s]["drivable"] < 1))
C = np.array([r[0] for r in R]); K = np.array([r[1] for r in R]); ph = np.array([r[2] for r in R]); gh = np.array([r[3] for r in R])
print("nominal flagged by corners:", (K[:, 0] > 0).sum(), " by center:", (C[:, 0] > 0).sum())
print("corner-off poses of the flagged nominal:", K[K[:, 0] > 0, 0], " center-off:", C[K[:, 0] > 0, 0])
print(f"{'rule':24}{'FA nom%':>8}{'det PM harm%':>13}{'det GA harm%':>13}")
for name, X, tol in [("corners tol0", K, 0), ("corners tol25", K, 25), ("center tol0", C, 0), ("center tol2", C, 2), ("center tol5", C, 5)]:
    f = X > tol
    print(f"{name:24}{100*f[:,0].mean():8.0f}{100*f[ph,1].mean():13.1f}{100*f[gh,2].mean():13.1f}")
