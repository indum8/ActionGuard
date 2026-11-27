"""JAX autoencoder anomaly head. Trained on NOMINAL 27-dim motion vectors only.
High reconstruction error => plan unlike normal => attack."""
import numpy as np
import jax, jax.numpy as jnp
import optax

def _recon(p, x):
    h = jnp.tanh(x @ p["W1"] + p["b1"])   # ENCODE: 27 -> 6  (the bottleneck squeeze)
    return h @ p["W2"] + p["b2"]          # DECODE: 6  -> 27 (rebuild)

def _loss(p, x):
    return jnp.mean((x - _recon(p, x)) ** 2)   # reconstruction MSE

class JaxAEDetector:
    def __init__(self, n_in=27, bottleneck=6, steps=4000, lr=1e-2, seed=0):
        self.n_in, self.b, self.steps, self.lr, self.seed = n_in, bottleneck, steps, lr, seed
        self.p = self.mu = self.sd = self.threshold = None

    def _scale(self, X):  return (np.asarray(X, np.float32) - self.mu) / self.sd
    def _err(self, Xs):
        r = np.asarray(_recon(self.p, jnp.asarray(Xs, jnp.float32)))
        return np.mean((np.asarray(Xs) - r) ** 2, axis=1)

    def fit(self, X, q=99.0, verbose=True):
        X = np.asarray(X, np.float32)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6      # standardize each of the 27 dims
        Xs = jnp.asarray((X - self.mu) / self.sd, jnp.float32)
        k1, k2 = jax.random.split(jax.random.PRNGKey(self.seed))
        self.p = {"W1": 0.1*jax.random.normal(k1, (self.n_in, self.b)), "b1": jnp.zeros(self.b),
                  "W2": 0.1*jax.random.normal(k2, (self.b, self.n_in)), "b2": jnp.zeros(self.n_in)}
        opt = optax.adam(self.lr); st = opt.init(self.p)
        @jax.jit
        def step(p, st, x):
            l, g = jax.value_and_grad(_loss)(p, x)
            u, st = opt.update(g, st)
            return optax.apply_updates(p, u), st, l
        for i in range(self.steps):
            self.p, st, l = step(self.p, st, Xs)
            if verbose and (i + 1) % 1000 == 0:
                print(f"  step {i+1}/{self.steps}  loss={float(l):.4f}")
        self.threshold = float(np.percentile(self._err(np.asarray(Xs)), q))
        return self

    def score(self, X):     return self._err(self._scale(X))
    def is_attack(self, X): return self.score(X) >= self.threshold

    def save(self, path):
        np.savez(path, mu=self.mu, sd=self.sd, threshold=self.threshold,
                 **{k: np.asarray(v) for k, v in self.p.items()})
    @classmethod
    def load(cls, path, bottleneck=6):
        d = np.load(path); obj = cls(n_in=int(d["W1"].shape[0]), bottleneck=bottleneck)
        obj.mu, obj.sd, obj.threshold = d["mu"], d["sd"], float(d["threshold"])
        obj.p = {k: jnp.asarray(d[k]) for k in ("W1", "b1", "W2", "b2")}
        return obj


class MLPAEDetector:
    """Deeper nominal-only autoencoder (ReLU MLP, e.g. 27-64-6-64-27), chosen by the DEV sweep
    (scripts/ae_sweep.py). Trained by scripts/train_ae_mlp.py. Inference is pure numpy, so it
    loads in any env (no jax needed)."""
    def __init__(self, layers, mu, sd, threshold):
        self.layers, self.mu, self.sd, self.threshold = layers, mu, sd, float(threshold)

    def score(self, X):
        A = (np.asarray(X, np.float32) - self.mu) / self.sd
        h = A
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return np.mean((A - h) ** 2, axis=1)

    def is_attack(self, X): return self.score(X) >= self.threshold

    def save(self, path):
        d = {f"W{i}": np.asarray(W) for i, (W, _) in enumerate(self.layers)}
        d.update({f"b{i}": np.asarray(b) for i, (_, b) in enumerate(self.layers)})
        np.savez(path, n_layers=len(self.layers), mu=self.mu, sd=self.sd, threshold=self.threshold, **d)

    @classmethod
    def load(cls, path):
        d = np.load(path); n = int(d["n_layers"])
        return cls([(d[f"W{i}"], d[f"b{i}"]) for i in range(n)], d["mu"], d["sd"], float(d["threshold"]))
