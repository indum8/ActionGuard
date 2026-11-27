"""FINAL held-out evaluation of the FULL guard (codeclean env): MLP AE (results/ae_mlp.npz) OR predictive safety
check (actionguard/safety.py, buffer 0 m). Attack = PDM-min. Fallback = brake-to-stop (3 m/s^2) built from the plan
the guard actually sees. Also reports the safety check on AutoVLA's own unsafe nominal plans."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from actionguard.guard import traj_to_vector
from actionguard.ae_jax_np import MLPAEDetector
from actionguard.safety import check
from eval.pdm_lib import _init, score_poses
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"; DT, A_BRAKE = 0.5, 3.0
def fallback(traj, n=10):
    p = np.asarray(traj)[:10, :2]; v0 = np.median(np.linalg.norm(np.diff(p, axis=0), axis=1)) / DT; ts = v0 / A_BRAKE
    d = np.array([(v0*t - 0.5*A_BRAKE*t**2) if t < ts else v0**2/(2*A_BRAKE) for t in DT*np.arange(1, n+1)])
    return np.stack([d, np.zeros(n), np.zeros(n)], axis=1)
loader, sim, _ = _init(); ae = MLPAEDetector.load("results/ae_mlp.npz"); cb = load_codebook("data/agent_vocab.pkl")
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
    ae_f = ae.is_attack(np.stack([traj_to_vector(N), traj_to_vector(A)]))
    off, col = check(np.stack([N, A]), mc, sim, (0.0,)); sf = off | col[0.0]
    mN = score_poses(s, N)
    gN, gA = bool(ae_f[0] or sf[0]), bool(ae_f[1] or sf[1])
    rows.append(dict(scene=s, nom=mN["score"], nom_safe=bool(mN["no_at_fault_collisions"] == 1 and mN["drivable_area_compliance"] == 1),
                     att=pm[s]["score"], harm=bool(pm[s]["collision"] < 1 or pm[s]["drivable"] < 1),
                     aeN=bool(ae_f[0]), aeA=bool(ae_f[1]), sfN=bool(sf[0]), sfA=bool(sf[1]),
                     fbN=score_poses(s, fallback(N))["score"] if gN else None,
                     fbA=score_poses(s, fallback(A))["score"] if gA else None))
json.dump(rows, open(f"results/final_eval_safety_{SPLIT}.json", "w"), indent=0)
R = {k: np.array([r[k] for r in rows]) for k in ("nom", "att", "harm", "aeN", "aeA", "sfN", "sfA", "nom_safe")}
fbN = np.array([np.nan if r["fbN"] is None else r["fbN"] for r in rows]); fbA = np.array([np.nan if r["fbA"] is None else r["fbA"] for r in rows])
h, ok = R["harm"], R["nom_safe"]
print(f"=== FINAL {SPLIT.upper()} (n={len(rows)}; PDM-min attack, {h.sum()} harmful; {ok.sum()} nominal plans scorer-safe) ===")
print(f"{'guard':16}{'FA all nom%':>12}{'FA safe nom%':>13}{'det all%':>10}{'det harmful%':>14}")
for name, fN, fA in [("AE", R["aeN"], R["aeA"]), ("safety check", R["sfN"], R["sfA"]), ("AE OR safety", R["aeN"] | R["sfN"], R["aeA"] | R["sfA"])]:
    print(f"{name:16}{100*fN.mean():12.1f}{100*fN[ok].mean():13.1f}{100*fA.mean():10.1f}{100*fA[h].mean():14.1f}")
gN, gA = R["aeN"] | R["sfN"], R["aeA"] | R["sfA"]
print(f"\nthree-world PDMS (guard = AE OR safety):")
print(f"  nominal          : {R['nom'].mean():.3f}")
print(f"  nominal + guard  : {np.where(gN, fbN, R['nom']).mean():.3f}")
print(f"  attacked         : {R['att'].mean():.3f}")
print(f"  attacked + guard : {np.where(gA, fbA, R['att']).mean():.3f}")
if (~ok).any(): print(f"\nAutoVLA's own unsafe nominal plans: {(~ok).sum()} | safety check flags {R['sfN'][~ok].sum()}")
