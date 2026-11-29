"""FINAL held-out evaluation of the FULL guard (codeclean env), via actionguard.guard.ActionGuard:
MLP AE (results/ae_mlp.npz) OR predictive safety check (buffer 0 m); a rejected plan is replaced by
brake_to_stop (3 m/s^2) built from the plan the guard actually sees. Attack = PDM-min.
Also reports the safety check on AutoVLA's own unsafe nominal plans. Usage: python scripts/11_eval_guard_unaware.py test"""
import os, sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decoder import load_codebook, decode_tokens
from actionguard.autoencoder_numpy import MLPAEDetector
from actionguard.guard import ActionGuard, brake_to_stop
from eval.navsim_score import _init, score_poses
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"
loader, sim, _ = _init(); cb = load_codebook("data/agent_vocab.pkl")
MODEL = os.environ.get("MODEL", "results/ae_mlp.npz")            # EXT split: results/ae_mlp_ext.npz
guard = ActionGuard(MLPAEDetector.load(MODEL), sim, buffer=0.0)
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
    f = guard.check(np.stack([N, A]), mc)                       # nominal and attacked plan
    ae_f, sf = f["ae"], f["offroad"] | f["collide"]
    mN = score_poses(s, N)
    gN, gA = bool(f["reject"][0]), bool(f["reject"][1])
    rows.append(dict(scene=s, nom=mN["score"], nom_safe=bool(mN["no_at_fault_collisions"] == 1 and mN["drivable_area_compliance"] == 1),
                     att=pm[s]["score"], harm=bool(pm[s]["collision"] < 1 or pm[s]["drivable"] < 1),
                     aeN=bool(ae_f[0]), aeA=bool(ae_f[1]), sfN=bool(sf[0]), sfA=bool(sf[1]),
                     fbN=score_poses(s, brake_to_stop(N))["score"] if gN else None,
                     fbA=score_poses(s, brake_to_stop(A))["score"] if gA else None))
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
