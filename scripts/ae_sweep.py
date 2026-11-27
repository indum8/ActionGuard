"""Autoencoder variant sweep on DEV (actionguard env). Nominal-only training; no attacks seen.
Protocol (same for every variant):
  train  : 90% of results/ae_train_27.npy (nominal, scenes disjoint from DEV/TEST)
  calib  : other 10% -> threshold = 98th pct of nominal error (2% false-alarm target)
  eval   : DEV nominal (FA), DEV PDM-min attacked (det on harmful, AUROC), DEV UADA attacked (generalization)"""
import sys, json, time
from pathlib import Path
import numpy as np, jax, jax.numpy as jnp, optax
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.decode import load_codebook, decode_tokens
from actionguard.guard import traj_to_vector

X = np.load("results/ae_train_27.npy").astype(np.float32)
rng = np.random.default_rng(20261124); idx = rng.permutation(len(X))
ncal = len(X) // 10; Xcal, Xtr = X[idx[:ncal]], X[idx[ncal:]]
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
S = lambda A: (np.asarray(A, np.float32) - mu) / sd

cb = load_codebook("data/agent_vocab.pkl")
pm = json.load(open("results/pdmmin_dev.json"))
dev_scenes = list(pm)
pm_v = np.stack([traj_to_vector(decode_tokens(pm[s]["perturbed_tokens"], cb)[:10]) for s in dev_scenes])
pm_h = np.array([pm[s]["collision"] < 1 or pm[s]["drivable"] < 1 for s in dev_scenes])
pr = np.load("results/pairs_dev.npz", allow_pickle=True)
nom_v = np.stack([traj_to_vector(t) for t in pr["nom"]])
ua_v = np.stack([traj_to_vector(t) for t in pr["att"]])

def init(key, sizes):
    ps = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        key, k = jax.random.split(key)
        ps.append({"W": jax.random.normal(k, (a, b)) * np.sqrt(1.0 / a), "b": jnp.zeros(b)})
    return ps

def fwd(ps, x, act):
    for i, l in enumerate(ps):
        x = x @ l["W"] + l["b"]
        if i < len(ps) - 1: x = act(x)
    return x

def train(sizes, act, seed, steps, lr, Xs):
    ps = init(jax.random.PRNGKey(seed), sizes)
    opt = optax.adam(optax.cosine_decay_schedule(lr, steps)); st = opt.init(ps)
    loss = lambda p, x: jnp.mean((x - fwd(p, x, act)) ** 2)
    @jax.jit
    def step(p, st, x):
        l, g = jax.value_and_grad(loss)(p, x); u, st = opt.update(g, st)
        return optax.apply_updates(p, u), st, l
    Xj = jnp.asarray(Xs)
    for _ in range(steps): ps, st, _l = step(ps, st, Xj)
    return ps

def err(models, act, A):
    A = jnp.asarray(S(A))
    return np.mean([np.mean((np.asarray(A) - np.asarray(fwd(p, A, act))) ** 2, 1) for p in models], 0)

def auroc(neg, pos):
    sc = np.r_[neg, pos]; r = np.argsort(np.argsort(sc)) + 1
    return (r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

def evaluate(name, models, act):
    thr = np.percentile(err(models, act, Xcal), 98)
    en, ep, eu = err(models, act, nom_v), err(models, act, pm_v), err(models, act, ua_v)
    return dict(name=name, auroc=auroc(en, ep), det_harm=100 * np.mean(ep[pm_h] >= thr),
                det_all=100 * np.mean(ep >= thr), fa=100 * np.mean(en >= thr),
                uada=100 * np.mean(eu >= thr), auroc_uada=auroc(en, eu))

tanh, relu = jnp.tanh, jax.nn.relu
V = [("base 27-6-27 tanh (current arch)", [27, 6, 27], tanh, 1),
     ("27-4-27 tanh", [27, 4, 27], tanh, 1),
     ("27-8-27 tanh", [27, 8, 27], tanh, 1),
     ("27-12-27 tanh", [27, 12, 27], tanh, 1),
     ("27-64-6-64-27 relu", [27, 64, 6, 64, 27], relu, 1),
     ("27-64-4-64-27 relu", [27, 64, 4, 64, 27], relu, 1),
     ("27-64-8-64-27 relu", [27, 64, 8, 64, 27], relu, 1),
     ("27-128-64-6-64-128-27 relu", [27, 128, 64, 6, 64, 128, 27], relu, 1),
     ("27-64-6-64-27 tanh", [27, 64, 6, 64, 27], tanh, 1),
     ("27-64-6-64-27 relu x5 ensemble", [27, 64, 6, 64, 27], relu, 5)]
Xs = S(Xtr)
print(f"train {Xtr.shape} calib {Xcal.shape} | DEV nominal {len(nom_v)}, PDM-min {len(pm_v)} "
      f"({pm_h.sum()} harmful), UADA {len(ua_v)}\n", flush=True)
hdr = f"{'variant':34}{'AUROC':>7}{'det-harm%':>10}{'det-all%':>9}{'FA%':>6}{'UADA%':>7}{'AUROC-U':>8}"
print(hdr); rows = []
for name, sizes, act, n in V:
    t = time.time()
    ms = [train(sizes, act, s, 6000, 3e-3, Xs) for s in range(n)]
    r = evaluate(name, ms, act); rows.append(r)
    print(f"{name:34}{r['auroc']:7.3f}{r['det_harm']:10.1f}{r['det_all']:9.1f}{r['fa']:6.0f}"
          f"{r['uada']:7.0f}{r['auroc_uada']:8.3f}   ({time.time()-t:.0f}s)", flush=True)
json.dump(rows, open("results/ae_sweep_dev.json", "w"), indent=1)

# reference: the CURRENT saved model at its paper threshold 0.254, same DEV data
from actionguard.ae_jax import JaxAEDetector
ae = JaxAEDetector.load("results/ae_model.npz")
en, ep, eu = ae.score(nom_v), ae.score(pm_v), ae.score(ua_v)
print(f"\n{'saved ae_model.npz @0.254':34}{auroc(en,ep):7.3f}{100*np.mean(ep[pm_h]>=0.254):10.1f}"
      f"{100*np.mean(ep>=0.254):9.1f}{100*np.mean(en>=0.254):6.0f}{100*np.mean(eu>=0.254):7.0f}{auroc(en,eu):8.3f}")
