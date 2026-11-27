"""Fast checks of the library (no navsim, no PDM scoring). Run either way:
    python -m pytest tests          (navsim env has pytest)
    python tests/test_core.py       (any env; prints PASS / SKIP / FAIL)
Tests that need the non-distributed AutoVLA data (data/agent_vocab.pkl, data/nominal_all_12146.jsonl)
or jax are skipped when those are missing."""
import sys, json, traceback
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from actionguard.decode import load_codebook, decode_tokens, decode_batch, ACTION_START_ID
from actionguard.guard import traj_to_vector, traj_to_vectors
from actionguard.attack import all_flip_candidates, shortlist_by_drift
from actionguard.ae_jax_np import MLPAEDetector as NumpyAE
from actionguard.runtime import brake_to_stop
from actionguard.physics import physics_flags

try:
    import pytest
    skip, raises = pytest.skip, pytest.raises
except ImportError:                                   # plain-python runner below
    class Skipped(Exception):
        pass

    def skip(msg):
        raise Skipped(msg)

    class raises:
        def __init__(self, exc): self.exc = exc
        def __enter__(self): return self
        def __exit__(self, et, ev, tb):
            if et is None: raise AssertionError(f"{self.exc.__name__} not raised")
            return issubclass(et, self.exc)

CODEBOOK, NOMINAL = ROOT / "data/agent_vocab.pkl", ROOT / "data/nominal_all_12146.jsonl"


def synthetic_codebook(seed=0):
    """2048 random segments with the real shape (6 sub-steps x 4 corners x xy)."""
    return np.random.default_rng(seed).normal(size=(2048, 6, 4, 2))


def random_tokens(rng, n=10):
    return [int(t) for t in ACTION_START_ID + rng.integers(0, 2048, n)]


def test_decode_matches_autovla_output():
    """Our numpy decoder reproduces AutoVLA's own decoded trajectories (first 300 navtest scenes)."""
    if not (CODEBOOK.exists() and NOMINAL.exists()):
        skip("AutoVLA data not present")
    cb = load_codebook(CODEBOOK)
    with open(NOMINAL) as f:
        recs = [json.loads(next(f)) for _ in range(300)]
    diff = max(np.abs(decode_tokens(r["action_token_ids"], cb)[:10] - np.array(r["trajectory"])[:10]).max() for r in recs)
    assert diff < 1e-4, diff


def test_decode_batch_equals_decode_tokens():
    cb, rng = synthetic_codebook(), np.random.default_rng(1)
    T = [random_tokens(rng) for _ in range(25)]
    loop = np.stack([decode_tokens(t, cb) for t in T])
    assert np.allclose(decode_batch(np.array(T), cb), loop, atol=1e-12)


def test_traj_to_vectors_equals_traj_to_vector():
    cb, rng = synthetic_codebook(), np.random.default_rng(2)
    P = decode_batch(np.array([random_tokens(rng) for _ in range(25)]), cb)
    V = traj_to_vectors(P)
    assert V.shape == (25, 27)
    assert np.array_equal(V, np.stack([traj_to_vector(p) for p in P]))


def test_flip_candidates_cover_every_valid_swap():
    cb, rng = synthetic_codebook(), np.random.default_rng(3)
    tokens = random_tokens(rng)
    meta, trajs, drift = all_flip_candidates(tokens, cb)
    assert len(meta) == 10 * 2047 and trajs.shape == (20470, 10, 3) and drift.shape == (20470,)
    assert len(set(meta)) == 20470                                   # no duplicates
    assert all(t != tokens[p] for p, t in meta)                      # no self-flips
    assert all(ACTION_START_ID <= t < ACTION_START_ID + 2048 for _, t in meta)   # only valid tokens
    assert (drift >= 0).all()
    with raises(ValueError):
        all_flip_candidates(tokens, cb, positions=[10])
    with raises(ValueError):
        all_flip_candidates(tokens, cb, positions=[])


def test_shortlist_is_top_k_by_drift():
    cb, rng = synthetic_codebook(), np.random.default_rng(4)
    tokens = random_tokens(rng)
    short = shortlist_by_drift(tokens, cb, k=50)
    d = [c["drift"] for c in short]
    _, _, drift = all_flip_candidates(tokens, cb)
    assert len(short) == 50 and d == sorted(d, reverse=True) and np.isclose(d[0], drift.max())
    for c in short:                                                  # exactly one token changed
        changed = [i for i, (a, b) in enumerate(zip(tokens, c["perturbed_tokens"])) if a != b]
        assert changed == [c["position"]]


def _random_detector(seed=5):
    rng = np.random.default_rng(seed)
    sizes = [27, 64, 6, 64, 27]
    layers = [(rng.normal(size=(a, b)) / np.sqrt(a), rng.normal(size=b) * 0.1) for a, b in zip(sizes[:-1], sizes[1:])]
    return layers, rng.normal(size=27), np.abs(rng.normal(size=27)) + 0.5


def test_autoencoder_threshold_rule():
    layers, mu, sd = _random_detector()
    X = np.random.default_rng(6).normal(size=(200, 27))
    ae = NumpyAE(layers, mu, sd, threshold=0.0)
    ae.threshold = float(np.median(ae.score(X)))
    assert np.array_equal(ae.is_attack(X), ae.score(X) >= ae.threshold)


def test_jax_autoencoder_matches_numpy():
    try:
        from actionguard.ae_jax import MLPAEDetector as JaxAE
    except ImportError:
        skip("jax not installed in this env")
    layers, mu, sd = _random_detector()
    X = np.random.default_rng(7).normal(size=(500, 27))
    e_np, e_jx = NumpyAE(layers, mu, sd, 1.0).score(X), JaxAE(layers, mu, sd, 1.0).score(X)
    assert np.max(np.abs(e_jx - e_np) / np.maximum(e_np, 1e-6)) < 1e-4


def test_brake_to_stop():
    v, a = 5.0, 3.0                                                  # straight plan at 5 m/s
    plan = np.stack([v * 0.5 * np.arange(1, 11), np.zeros(10), np.zeros(10)], axis=1)
    fb = brake_to_stop(plan, a_brake=a)
    assert fb.shape == (10, 3) and (fb[:, 1:] == 0).all()
    assert (np.diff(fb[:, 0]) >= -1e-12).all()                      # never moves backwards
    assert np.isclose(fb[-1, 0], v ** 2 / (2 * a))                  # stops after v^2 / 2a
    assert np.isclose(fb[0, 0], v * 0.5 - 0.5 * a * 0.25)           # first step: v t - a t^2 / 2



def test_physics_baseline():
    v = 5.0                                                          # driving straight on at the current speed
    plan = np.stack([v * 0.5 * np.arange(1, 11), np.zeros(10), np.zeros(10)], axis=1)
    assert not physics_flags(plan, v)
    reverse = plan.copy(); reverse[:, 0] *= -1                       # same speed, opposite direction at once
    assert physics_flags(reverse, v)                                 # needs |dv/dt| = 2v / 0.5 s = 20 m/s^2
    assert list(physics_flags(np.stack([plan, reverse]), v)) == [False, True]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print(f"PASS  {name}")
        except Exception as e:
            if type(e).__name__ in ("Skipped", "Skip"):
                print(f"SKIP  {name}: {e}")
            else:
                failed += 1; print(f"FAIL  {name}"); traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed or skipped")
    sys.exit(1 if failed else 0)
