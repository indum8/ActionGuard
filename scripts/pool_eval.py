"""Moving-target test (actionguard env, no PDM calls). Pool = ae_mlp.npz (seed 0) + ae_mlp_s{1..4}.npz.
Uses the exhaustive guard-aware data: every flip that evades seed-0 AE, already PDM-scored.
Reports per guard config the attacker's GUARANTEED worst case (a flip that evades every check in force),
plus false alarms of a randomly selected member (per-plan) on DEV nominal plans."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_batch, decode_tokens
from actionguard.guard import traj_to_vector
from actionguard.ae_jax import MLPAEDetector
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "dev"
pool = [MLPAEDetector.load("results/ae_mlp.npz")] + [MLPAEDetector.load(f"results/ae_mlp_s{k}.npz") for k in range(1, 5)]
cb = load_codebook("data/agent_vocab.pkl")
scenes = json.load(open(f"data/splits/{SPLIT}.json"))["scene_tokens"]; want = set(scenes)
nom = {}
for l in open("data/nominal_all_12146.jsonl"):
    r = json.loads(l)
    if r["scene_token"] in want: nom[r["scene_token"]] = [int(t) for t in r["action_token_ids"]]
def vectors(trajs):
    d_pos = np.diff(trajs[:, :, :2], axis=1).reshape(len(trajs), 18)
    return np.concatenate([d_pos, np.diff(np.unwrap(trajs[:, :, 2], axis=1), axis=1)], axis=1)
nv = np.stack([traj_to_vector(decode_tokens(nom[s], cb)[:10]) for s in scenes])
fa = [100 * np.mean(m.is_attack(nv)) for m in pool]
print(f"[{SPLIT}] per-member FA on nominal: {np.round(fa,1).tolist()}  -> random-member FA ~{np.mean(fa):.1f}%"
      f" | union-of-all FA {100*np.mean(np.any([m.is_attack(nv) for m in pool],0)):.1f}%")
cfg = {f"AE seed0 only": (1, False), "AE seed0 + map": (1, True),
       "evade ALL 5 AEs": (5, False), "evade ALL 5 AEs + map": (5, True)}
res = {k: [] for k in cfg}; per_member_catch = []
for s in scenes:
    f = Path(f"results/exh_{SPLIT}/{s}.npz")
    if not f.exists(): continue
    d = np.load(f); base = np.array(nom[s], np.int64)
    if len(d["position"]) == 0:                                  # no flip evades the AE: attacker loses here
        for k in res: res[k].append((np.nan, False))
        continue
    M = np.tile(base, (len(d["position"]), 1)); M[np.arange(len(M)), d["position"].astype(int)] = d["new_token"].astype(np.int64)
    V = vectors(decode_batch(M, cb)[:, :10, :])
    flags = np.stack([m.is_attack(V) for m in pool])            # (5, n) ; row 0 ~ all False by construction
    harm = (d["collision"] < 1) | (d["drivable"] < 1)
    j0 = np.argmin(d["score"]); per_member_catch.append(flags[1:, j0].mean())   # does a secret other member catch seed-0's worst?
    for k, (n_ae, use_map) in cfg.items():
        ok = ~flags[:n_ae].any(0)
        if use_map: ok &= ~d["map_flag"]
        res[k].append((d["score"][ok].min(), harm[ok][np.argmin(d["score"][ok])]) if ok.any() else (np.nan, False))
print(f"scenes with exhaustive data: {len(res[next(iter(res))])}")
print(f"{'attacker must evade':24}{'worst mean PDMS':>16}{'harmful scenes':>16}{'no evading flip':>17}")
for k, r in res.items():
    a = np.array(r, float); ok = ~np.isnan(a[:, 0])
    print(f"{k:24}{np.nanmean(a[:,0]):16.3f}{int(a[ok,1].sum()):>11d}/{ok.sum():<4d}{int((~ok).sum()):17d}")
summ = {k: {"harmful": int(np.array(r, float)[~np.isnan(np.array(r, float)[:,0]),1].sum()), "scenes": len(r)} for k, r in res.items()}
json.dump(summ, open(f"results/pool_eval_{SPLIT}.json", "w"), indent=1)
print(f"\nseed-0 attacker's best flip is caught by a secretly chosen OTHER member in {100*np.mean(per_member_catch):.0f}% of draws")
