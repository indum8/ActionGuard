"""Single-token attacks on AutoVLA action tokens (one token replaced by another valid token).

1. PDM-min (guard-unaware): shortlist flips by trajectory deviation (cheap, batched), PDM-score the
   top-K, keep the flip with the LOWEST PDM score.            -> pdm_min_attack
2. Guard-aware (exhaustive): keep every flip the detector does NOT flag (and that passes an optional
   extra check, e.g. the predictive safety check), PDM-score ALL of them, keep the lowest.
                                                                -> evading_flips, guard_aware_attack
Pure numpy via decoder.py; the PDM scorer, detector and extra check are injected by the caller, so this
module stays navsim- and jax-free and importable in any env."""
import numpy as np
from .decoder import decode_tokens, decode_batch, ACTION_START_ID
from .features import traj_to_vectors


def all_flip_candidates(tokens, codebook, positions=None, action_start_id=ACTION_START_ID):
    """Every one-token flip of `tokens` (2047 replacements per position, self-flips
    excluded), decoded, with deviation from nominal.
    Returns (meta, trajs, drift): meta[i]=(position, new_token), trajs=(C,10,3), drift=(C,)."""
    tokens = [int(t) for t in tokens]
    positions = range(len(tokens)) if positions is None else positions
    N = decode_tokens(tokens, codebook)[:10]
    base = np.array(tokens, dtype=np.int64)
    allids = action_start_id + np.arange(codebook.shape[0])
    blocks, meta = [], []
    for p in positions:
        if not 0 <= p < len(tokens):
            raise ValueError(f"position {p} out of range 0..{len(tokens) - 1}")
        ids = allids[allids != base[p]]
        M = np.tile(base, (len(ids), 1)); M[:, p] = ids
        blocks.append(M); meta += [(p, int(t)) for t in ids]
    if not blocks:
        raise ValueError("no positions to attack")
    trajs = decode_batch(np.concatenate(blocks, 0), codebook)[:, :10, :]
    drift = np.mean(np.linalg.norm(trajs[:, :, :2] - N[None, :, :2], axis=2), axis=1)
    return meta, trajs, drift


def shortlist_by_drift(tokens, codebook, k=50, positions=None, action_start_id=ACTION_START_ID):
    """Top-k one-token flips by trajectory deviation (the cheap shortlist for PDM-min)."""
    tokens = [int(t) for t in tokens]
    meta, _trajs, drift = all_flip_candidates(tokens, codebook, positions, action_start_id)
    out = []
    for j in np.argsort(drift)[::-1][:k]:
        p, nid = meta[j]
        out.append({"position": p, "new_token": nid,
                    "perturbed_tokens": [nid if i == p else t for i, t in enumerate(tokens)],
                    "drift": float(drift[j])})
    return out


def pdm_min_attack(tokens, codebook, pdm_score_fn, k=50, positions=None,
                   action_start_id=ACTION_START_ID):
    """Shortlist top-k by drift, PDM-score each, keep the flip with the LOWEST score.
    pdm_score_fn(trajectory) -> dict with key 'score' (caller supplies, using navsim/navsim_score)."""
    best = None
    for c in shortlist_by_drift(tokens, codebook, k, positions, action_start_id):
        traj = decode_tokens(c["perturbed_tokens"], codebook)[:10]
        sc = pdm_score_fn(traj)
        if best is None or sc["score"] < best["pdms"]:
            best = {"pdms": float(sc["score"]), "position": c["position"],
                    "new_token": c["new_token"], "perturbed_tokens": c["perturbed_tokens"],
                    "drift": c["drift"], "metrics": sc}
    return best


def evading_flips(tokens, codebook, detector, positions=None, action_start_id=ACTION_START_ID):
    """Every one-token flip the detector does NOT flag (score < threshold).
    detector: any object with score(X:(B,27)) -> (B,) and .threshold (e.g. MLPAEDetector).
    Returns (meta, trajs, drift, err) restricted to the evading flips."""
    meta, trajs, drift = all_flip_candidates(tokens, codebook, positions, action_start_id)
    err = detector.score(traj_to_vectors(trajs))
    ok = np.where(err < detector.threshold)[0]
    return [meta[j] for j in ok], trajs[ok], drift[ok], err[ok]


def guard_aware_attack(tokens, codebook, detector, pdm_score_fn, extra_check=None, positions=None,
                       action_start_id=ACTION_START_ID):
    """Exhaustive guard-aware attack: PDM-score EVERY flip that evades the detector and, if given,
    extra_check(trajs:(B,10,3)) -> (B,) bool flags (True = rejected). Returns the lowest-scoring
    survivor (None if no flip survives) and the number of survivors."""
    meta, trajs, drift, err = evading_flips(tokens, codebook, detector, positions, action_start_id)
    if extra_check is not None and len(trajs):
        keep = ~np.asarray(extra_check(trajs), bool)
        meta, trajs, drift, err = [m for m, k in zip(meta, keep) if k], trajs[keep], drift[keep], err[keep]
    best = None
    for (p, nid), traj, dr in zip(meta, trajs, drift):
        sc = pdm_score_fn(traj)
        if best is None or sc["score"] < best["pdms"]:
            best = {"pdms": float(sc["score"]), "position": p, "new_token": nid, "drift": float(dr), "metrics": sc}
    return best, len(meta)
