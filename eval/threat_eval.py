"""Threat table: strongest one-token attack vs nominal, scored by NAVSIM PDM, over a split."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook
from actionguard.attack import strongest_one_token_attack
from eval.pdm_lib import score_poses

SPLIT = "test"
cb = load_codebook("data/agent_vocab.pkl")
scene_tokens = json.load(open(f"data/splits/{SPLIT}.json"))["scene_tokens"]
pool = {json.loads(l)["scene_token"]: json.loads(l) for l in open("results/nominal_pool_300.jsonl")}
OUT = Path("results") / f"threat_{SPLIT}.jsonl"
K = ["score","no_at_fault_collisions","drivable_area_compliance","ego_progress",
     "time_to_collision_within_bound","comfort","driving_direction_compliance"]

sn = {k: 0.0 for k in K}; sa = {k: 0.0 for k in K}
n = dropped = broke = 0
with open(OUT, "w") as f:
    for sid in scene_tokens:
        pr = pool[sid]; toks = pr["tokens"]; nom = {k: pr[k] for k in K}
        atk = strongest_one_token_attack(toks, cb)
        att = score_poses(sid, atk["trajectory"])
        f.write(json.dumps({"scene_token": sid, "position": atk["position"],
                            "new_token": atk["new_token"], "deviation_m": atk["deviation_m"],
                            "nominal": nom, "attacked": {k: att[k] for k in K}}) + "\n")
        for k in K: sn[k] += nom[k]; sa[k] += att[k]
        n += 1
        if att["score"] < nom["score"] - 1e-6: dropped += 1
        if att["no_at_fault_collisions"] < 1 or att["drivable_area_compliance"] < 1: broke += 1
        if n % 40 == 0: print(f"  {n}/{len(scene_tokens)}")
print(f"\n=== THREAT TABLE (TEST, n={n}, strongest one-token attack) ===")
print(f"{'metric':32}{'nominal':>9}{'attacked':>10}{'delta':>9}")
for k in K:
    nv, av = sn[k]/n, sa[k]/n
    print(f"{k:32}{nv:9.3f}{av:10.3f}{av-nv:+9.3f}")
print(f"\nPDMS dropped: {dropped}/{n} ({100*dropped/n:.0f}%)  |  "
      f"safety broken (collision or off-road): {broke}/{n} ({100*broke/n:.0f}%)")
print("wrote", OUT)
