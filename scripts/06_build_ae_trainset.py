"""AE training matrix: traj_to_vector over clean nominal plans, scenes DISJOINT
from DEV/TEST. Standardized to 10-point plans; skips any shorter record. AE_N=11859 is the evaluated setting.
EXCLUDE=dev,test (default) lists held-out splits; OUT sets the output file (EXT model: EXCLUDE=dev,test,ext)."""
import os, sys, json, random
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decoder import load_codebook, decode_tokens
from actionguard.features import traj_to_vector

N, SEED = int(os.environ.get("AE_N", "11859")), 20261124
cb = load_codebook("data/agent_vocab.pkl")
EXCLUDE = os.environ.get("EXCLUDE", "dev,test").split(",")
OUT = os.environ.get("OUT", "results/ae_train_27.npy")
held = set().union(*(json.load(open(f"data/splits/{x}.json"))["scene_tokens"] for x in EXCLUDE))
recs = [json.loads(l) for l in open("data/nominal_all_12146.jsonl")
        if json.loads(l)["scene_token"] not in held]
random.Random(SEED).shuffle(recs)
vecs, skipped = [], 0
for r in recs:
    tr = decode_tokens(r["action_token_ids"], cb)
    if len(tr) < 10:
        skipped += 1; continue
    vecs.append(traj_to_vector(tr))
    if len(vecs) >= N:
        break
X = np.stack(vecs)
Path("results").mkdir(exist_ok=True)
np.save(OUT, X)
print("AE training matrix:", X.shape, "| skipped(<10pts):", skipped)
print("per-dim mean[:5]:", X.mean(0)[:5].round(3))
print("per-dim std [:5] :", X.std(0)[:5].round(3))
print("saved", OUT, "| excluded splits:", EXCLUDE)
