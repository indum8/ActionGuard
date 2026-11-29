"""Train the chosen deeper AE (27-64-6-64-27 ReLU) on nominal plans only; save results/ae_mlp.npz.
Same protocol as scripts/07_ae_sweep.py: 90% train / 10% calibration (seed 20261124);
threshold = 98th pct of calibration-nominal error (2% false-alarm target)."""
import sys
from pathlib import Path
import numpy as np, jax, jax.numpy as jnp, optax
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from actionguard.autoencoder import MLPAEDetector

SIZES, STEPS, LR = [27, 64, 6, 64, 27], 6000, 3e-3
import os
SEED = 0
TRAIN = os.environ.get("TRAIN", "results/ae_train_27.npy")   # EXT model: results/ae_train_ext.npy
OUT = os.environ.get("OUT", "results/ae_mlp.npz")                 # EXT model: results/ae_mlp_ext.npz
X = np.load(TRAIN).astype(np.float32)
idx = np.random.default_rng(20261124).permutation(len(X)); ncal = len(X) // 10
Xcal, Xtr = X[idx[:ncal]], X[idx[ncal:]]
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
Xs = jnp.asarray((Xtr - mu) / sd)

key = jax.random.PRNGKey(SEED); ps = []
for a, b in zip(SIZES[:-1], SIZES[1:]):
    key, k = jax.random.split(key)
    ps.append({"W": jax.random.normal(k, (a, b)) * np.sqrt(1.0 / a), "b": jnp.zeros(b)})
def fwd(ps, x):
    for i, l in enumerate(ps):
        x = x @ l["W"] + l["b"]
        if i < len(ps) - 1: x = jax.nn.relu(x)
    return x
opt = optax.adam(optax.cosine_decay_schedule(LR, STEPS)); st = opt.init(ps)
@jax.jit
def step(p, st, x):
    l, g = jax.value_and_grad(lambda p, x: jnp.mean((x - fwd(p, x)) ** 2))(p, x)
    u, st = opt.update(g, st); return optax.apply_updates(p, u), st, l
for i in range(STEPS):
    ps, st, l = step(ps, st, Xs)
    if (i + 1) % 2000 == 0: print(f"  step {i+1}/{STEPS} loss={float(l):.4f}")

det = MLPAEDetector([(np.asarray(l["W"]), np.asarray(l["b"])) for l in ps], mu, sd, 0.0)
det.threshold = float(np.percentile(det.score(Xcal), 98))
e_tr, e_cal = det.score(Xtr), det.score(Xcal)
print(f"train err median={np.median(e_tr):.4f} | calib err median={np.median(e_cal):.4f}")
print(f"threshold (98th pct calib) = {det.threshold:.4f} | train FA={100*np.mean(e_tr>=det.threshold):.1f}%")
det.save(OUT); print("saved", OUT)
