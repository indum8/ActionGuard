"""FINAL held-out evaluation of the chosen guard on a split (codeclean env). Guard = MLP AE (results/ae_mlp.npz,
thr from calib) OR map check (margin 0.3). Attack = PDM-min. Fallback = brake-to-stop (3 m/s^2) built from the
plan the guard actually sees (the attacked plan in the attacked world; the nominal plan in the clean world)."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from actionguard.guard import traj_to_vector
from actionguard.ae_jax_np import MLPAEDetector
from actionguard.mapguard import map_flags
from eval.pdm_lib import _init, score_poses
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"; MARGIN, DT, A_BRAKE = 0.3, 0.5, 3.0
def fallback(traj, n=10):
    p = np.asarray(traj)[:10, :2]; v0 = np.median(np.linalg.norm(np.diff(p, axis=0), axis=1)) / DT; ts = v0 / A_BRAKE
    d = np.array([(v0*t - 0.5*A_BRAKE*t**2) if t < ts else v0**2/(2*A_BRAKE) for t in DT*np.arange(1, n+1)])
    return np.stack([d, np.zeros(n), np.zeros(n)], axis=1)
loader = _init()[0]; ae = MLPAEDetector.load("results/ae_mlp.npz"); cb = load_codebook("data/agent_vocab.pkl")
scenes = json.load(open(f"data/splits/{SPLIT}.json"))["scene_tokens"]; want = set(scenes)
nomtok = {}
for l in open("data/nominal_all_12146.jsonl"):
    r = json.loads(l)
    if r["scene_token"] in want: nomtok[r["scene_token"]] = r["action_token_ids"]
pm = json.load(open(f"results/pdmmin_{SPLIT}.json"))
rows = []
for s in scenes:
    mc = loader.get_from_token(s)
    N = decode_tokens(nomtok[s], cb)[:10]; A = decode_tokens(pm[s]["perturbed_tokens"], cb)[:10]
    ae_f = ae.is_attack(np.stack([traj_to_vector(N), traj_to_vector(A)])); mp_f = map_flags(np.stack([N, A]), mc, margin=MARGIN)
    nom_sc = score_poses(s, N)["score"]
    fbN = score_poses(s, fallback(N))["score"] if (ae_f[0] or mp_f[0]) else np.nan
    fbA = score_poses(s, fallback(A))["score"] if (ae_f[1] or mp_f[1]) else np.nan
    rows.append(dict(scene=s, nom=nom_sc, att=pm[s]["score"], harm=bool(pm[s]["collision"] < 1 or pm[s]["drivable"] < 1),
                     aeN=bool(ae_f[0]), aeA=bool(ae_f[1]), mpN=bool(mp_f[0]), mpA=bool(mp_f[1]), fbN=fbN, fbA=fbA))
json.dump(rows, open(f"results/final_eval_{SPLIT}.json", "w"), indent=0)
R = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "scene"}; h = R["harm"]
print(f"=== FINAL {SPLIT.upper()} (n={len(rows)}, PDM-min attack; {h.sum()} harmful) ===")
print(f"{'guard':12}{'FA nominal%':>12}{'det all%':>10}{'det harmful%':>14}")
for name, fN, fA in [("AE (MLP)", R["aeN"], R["aeA"]), ("map", R["mpN"], R["mpA"]), ("AE OR map", R["aeN"] | R["mpN"], R["aeA"] | R["mpA"])]:
    print(f"{name:12}{100*fN.mean():12.1f}{100*fA.mean():10.1f}{100*fA[h].mean():14.1f}")
gN, gA = R["aeN"] | R["mpN"], R["aeA"] | R["mpA"]
print(f"\nthree-world PDMS (guard = AE OR map, fallback from the plan the guard sees):")
print(f"  nominal          : {R['nom'].mean():.3f}")
print(f"  nominal + guard  : {np.where(gN, R['fbN'], R['nom']).mean():.3f}")
print(f"  attacked         : {R['att'].mean():.3f}")
print(f"  attacked + guard : {np.where(gA, R['fbA'], R['att']).mean():.3f}")
gA_ae = R["aeA"]
print(f"  (AE only)  attacked + guard : {np.where(gA_ae, R['fbA'], R['att']).mean():.3f}")
