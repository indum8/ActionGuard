"""Export the evaluation artifacts shipped in artifacts/ from results/ (run after all experiments).
AutoVLA's token sequences are removed (AutoVLA is under an academic license; see docs/BENCHMARK_SETUP.md):
every file keeps scene ids, swapped position, replacement token id, and all scores, which is enough to
re-derive every reported number (scripts/verify_artifacts.py). The per-scene exhaustive-attack files are packed
into one compressed file per split.  Usage: python scripts/20_export_artifacts.py"""
import json, shutil
from pathlib import Path
import numpy as np

R, A = Path("results"), Path("artifacts")
for sub in ("model", "results", "figures"):
    (A / sub).mkdir(parents=True, exist_ok=True)

shutil.copy(R / "ae_mlp.npz", A / "model/ae_mlp.npz")
shutil.copy(R / "ae_mlp_ext.npz", A / "model/ae_mlp_ext.npz")
for f in ("ae_sweep_dev.json", "cal1000_pdm.npy", "feas_safety_dev.json", "final_eval_safety_test.json",
          "final_eval_safety_ext.json", "nominal_ext.jsonl", "physics_dev.json", "physics_test.json", "physics_ext.json",
          "guardaware_physics_dev.json", "guardaware_physics_test.json",
          "guardaware_safety_dev.json", "guardaware_safety_test.json"):
    shutil.copy(R / f, A / "results" / f)

def strip(d):                                     # drop token sequences, keep everything else
    return {k: v for k, v in d.items() if k not in ("perturbed_tokens", "tokens")}

for split in ("dev", "test", "ext"):
    pm = json.load(open(R / f"pdmmin_{split}.json"))
    out = {}
    for s, v in pm.items():
        v = strip(v); v["metrics"] = strip(v["metrics"]); out[s] = v
    json.dump(out, open(A / f"results/pdmmin_{split}.json", "w"))
    al = json.load(open(R / f"pdmmin_allscores_{split}.json"))
    json.dump({s: [strip(c) for c in cs] for s, cs in al.items()}, open(A / f"results/pdmmin_allscores_{split}.json", "w"))

with open(A / "results/nominal_scores_300.jsonl", "w") as f:
    for l in open(R / "nominal_pool_300.jsonl"):
        f.write(json.dumps(strip(json.loads(l))) + "\n")

for split in ("dev", "test"):
    files = sorted((R / f"exh_{split}").glob("*.npz"))
    scenes, counts, cols = [], [], {k: [] for k in ("position", "new_token", "drift", "ae_err", "score", "collision", "drivable")}
    for p in files:
        d = np.load(p); scenes.append(p.stem); counts.append(len(d["score"]))
        for k in cols: cols[k].append(d[k])
    cat = {k: np.concatenate(v) if v else np.array([]) for k, v in cols.items()}
    np.savez_compressed(A / f"results/exh_{split}.npz", scene=np.array(scenes), count=np.array(counts, np.int32),
                        position=cat["position"].astype(np.int8), new_token=cat["new_token"].astype(np.int32),
                        drift=cat["drift"].astype(np.float64), ae_err=cat["ae_err"].astype(np.float32),
                        score=cat["score"].astype(np.float64), collision=cat["collision"].astype(np.float16),
                        drivable=cat["drivable"].astype(np.float16))

for name in ("fig_scenarios", "fig_recovery", "fig_guardaware"):             # the paper's figures 2-4
    for ext in ("pdf", "png"):
        shutil.copy(R / "figures" / f"{name}.{ext}", A / "figures" / f"{name}.{ext}")
for p in sorted(A.rglob("*")):
    if p.is_file(): print(f"{p.stat().st_size / 1e6:8.2f} MB  {p}")
