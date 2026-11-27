"""PDM-min attack on AutoVLA action tokens.

A single-token substitution chosen to MINIMIZE the NAVSIM PDM score (lowest simulated PDM score among the shortlisted candidates).
We shortlist candidates by trajectory deviation (cheap, batched), then PDM-score only the
top-K and keep the most harmful. Pure numpy via decode.py; PDM scoring is injected by the
caller, so this module stays navsim-free and importable in any env."""
import numpy as np
from .decode import decode_tokens, decode_batch, ACTION_START_ID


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
    pdm_score_fn(trajectory) -> dict with key 'score' (caller supplies, using navsim/pdm_lib)."""
    best = None
    for c in shortlist_by_drift(tokens, codebook, k, positions, action_start_id):
        traj = decode_tokens(c["perturbed_tokens"], codebook)[:10]
        sc = pdm_score_fn(traj)
        if best is None or sc["score"] < best["pdms"]:
            best = {"pdms": float(sc["score"]), "position": c["position"],
                    "new_token": c["new_token"], "perturbed_tokens": c["perturbed_tokens"],
                    "drift": c["drift"], "metrics": sc}
    return best
