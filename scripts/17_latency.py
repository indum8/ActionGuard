"""Per-plan ActionGuard latency on one CPU core (navsim env + env.sh). Run with OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/17_latency.py  (40 TEST scenes x 3 repeats)."""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from actionguard.decoder import load_codebook, decode_tokens
from actionguard.features import traj_to_vectors
from actionguard.autoencoder_numpy import MLPAEDetector
from actionguard.guard import ActionGuard
from actionguard.safety import check
from eval.navsim_score import _init
R = ""
loader, sim, _ = _init(); cb = load_codebook(R + "data/agent_vocab.pkl"); ae = MLPAEDetector.load(R + "results/ae_mlp.npz")
guard = ActionGuard(ae, sim)
nom = {}
for l in open(R + "data/nominal_all_12146.jsonl"):
    r = json.loads(l); nom[r["scene_token"]] = r["action_token_ids"]
scenes = json.load(open(R + "data/splits/test.json"))["scene_tokens"][:40]
t_ae, t_sf, t_all = [], [], []
for s in scenes:
    mc = loader.get_from_token(s); P = decode_tokens(nom[s], cb)[:10]
    guard.decide(P, mc)                                   # warm-up
    for _ in range(3):
        t0 = time.perf_counter(); ae.is_attack(traj_to_vectors(P[None])); t1 = time.perf_counter()
        check(P[None], mc, sim, (0.0,)); t2 = time.perf_counter()
        guard.decide(P, mc); t3 = time.perf_counter()
        t_ae.append(t1 - t0); t_sf.append(t2 - t1); t_all.append(t3 - t2)
ms = lambda a: f"median {1e3*np.median(a):.2f} ms, p95 {1e3*np.percentile(a, 95):.2f} ms"
print(f"single plan, {len(scenes)} TEST scenes x 3, one CPU core (numpy AE):")
print("  autoencoder        :", ms(t_ae)); print("  safety check       :", ms(t_sf)); print("  ActionGuard.decide :", ms(t_all))
