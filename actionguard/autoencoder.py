"""Autoencoder detector, JAX version (actionguard env). Trained with JAX/optax (scripts/08_train_autoencoder.py,
scripts/07_ae_sweep.py) and scored with a jitted JAX forward pass. Same weights, file format and API as the
numpy copy in autoencoder_numpy.py. Works with jax 0.6.2 (actionguard env) and jax 0.4.30 (navsim env)."""
import numpy as np
import jax, jax.numpy as jnp
from .autoencoder_numpy import MLPAEDetector as _NumpyMLPAEDetector


@jax.jit
def _recon_error(layers, mu, sd, X):
    A = (X - mu) / sd
    h = A
    for i, (W, b) in enumerate(layers):
        h = h @ W + b
        if i < len(layers) - 1:
            h = jax.nn.relu(h)
    return jnp.mean((A - h) ** 2, axis=1)


class MLPAEDetector(_NumpyMLPAEDetector):
    """Nominal-only ReLU MLP autoencoder (27-64-6-64-27), scored in JAX. save/load/is_attack inherited."""
    def __init__(self, layers, mu, sd, threshold):
        super().__init__(layers, mu, sd, threshold)
        self._jl = tuple((jnp.asarray(W, jnp.float32), jnp.asarray(b, jnp.float32)) for W, b in layers)
        self._jmu, self._jsd = jnp.asarray(mu, jnp.float32), jnp.asarray(sd, jnp.float32)

    def score(self, X):
        return np.asarray(_recon_error(self._jl, self._jmu, self._jsd, jnp.asarray(X, jnp.float32)))
