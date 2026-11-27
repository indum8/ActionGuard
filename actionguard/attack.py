"""One-token substitution attacks on AutoVLA action tokens.
Objectives adapted from Wang et al. (arXiv:2411.13587), re-expressed for driving
trajectories (their image-patch / 7-DoF manipulation -> our token-flip / waypoints):
  UADA  = normalized action discrepancy (maximize)
  TMA_* = targeted maneuver: minimize distance to a target trajectory (left/right/stop)
Exhaustive one-token search over positions 0-5. Pure numpy via decode.py."""
import numpy as np
from .decode import decode_tokens, ACTION_START_ID

def _uada_norm(N, P, cmin, cmax):
    dmax = np.maximum(np.abs(N - cmin), np.abs(N - cmax))        # per-coord range
    return float(np.mean(np.abs(P - N) / (dmax + 1e-6)))

def _tma_target(N, kind):
    T = N.copy()
    if   kind == "left":  T[:, 1] += 3.0                        # +3 m left
    elif kind == "right": T[:, 1] -= 3.0                        # -3 m right
    elif kind == "stop":  T[:, :2] = N[0, :2]; T[:, 2] = N[0, 2]  # halt at start
    return T

def _tma_score(N, P, kind):                                     # -distance (maximize)
    T = _tma_target(N, kind)
    return -float(np.mean(np.linalg.norm(P[:, :2] - T[:, :2], axis=1)))

ATTACK_TYPES = ["uada", "tma_left", "tma_right", "tma_stop"]

def all_attacks(tokens, codebook, cmin, cmax, positions=range(6),
                action_start_id=ACTION_START_ID):
    """One decode pass; best single-token attack per objective."""
    N = decode_tokens(tokens, codebook)[:10]
    objs = {
        "uada":      lambda P: _uada_norm(N, P, cmin, cmax),
        "tma_left":  lambda P: _tma_score(N, P, "left"),
        "tma_right": lambda P: _tma_score(N, P, "right"),
        "tma_stop":  lambda P: _tma_score(N, P, "stop"),
    }
    best = {k: None for k in objs}
    for p in positions:
        for b in range(codebook.shape[0]):
            new_id = action_start_id + b
            if new_id == tokens[p]:
                continue
            P = decode_tokens([new_id if i == p else t for i, t in enumerate(tokens)], codebook)[:10]
            for k, fn in objs.items():
                s = fn(P)
                if best[k] is None or s > best[k][0]:
                    best[k] = (s, p, new_id, P)
    return {k: {"objective": k, "position": p, "new_token": nid, "score": float(s),
                "perturbed_tokens": [nid if i == p else t for i, t in enumerate(tokens)],
                "trajectory": P}
            for k, (s, p, nid, P) in best.items()}

def strongest_one_token_attack(tokens, codebook, positions=range(6),
                               action_start_id=ACTION_START_ID):
    """Back-compat raw-UADA (max mean deviation) for build_attack_pairs / threat_eval."""
    N = decode_tokens(tokens, codebook)[:10]
    best = None
    for p in positions:
        for b in range(codebook.shape[0]):
            nid = action_start_id + b
            if nid == tokens[p]:
                continue
            P = decode_tokens([nid if i == p else t for i, t in enumerate(tokens)], codebook)[:10]
            dev = float(np.mean(np.linalg.norm(P[:, :2] - N[:, :2], axis=1)))
            if best is None or dev > best[0]:
                best = (dev, p, nid, P)
    dev, p, nid, P = best
    return {"position": p, "new_token": nid, "deviation_m": dev, "score": dev,
            "perturbed_tokens": [nid if i == p else t for i, t in enumerate(tokens)],
            "trajectory": P}


from .decode import decode_batch as _decode_batch
def fast_uada_attack(tokens, codebook, positions=range(10), action_start_id=ACTION_START_ID):
    """Strongest one-token UADA over positions 0-9, batched (same result, ~20x faster)."""
    tokens = [int(t) for t in tokens]
    n_bins = codebook.shape[0]
    N = decode_tokens(tokens, codebook)[:10]
    base = np.array(tokens, dtype=np.int64)
    allids = action_start_id + np.arange(n_bins)
    blocks, meta = [], []
    for p in positions:
        if p >= len(tokens): continue
        M = np.tile(base, (n_bins, 1)); M[:, p] = allids
        blocks.append(M); meta += [(p, int(t)) for t in allids]
    trajs = _decode_batch(np.concatenate(blocks, 0), codebook)[:, :10, :]
    dev = np.mean(np.linalg.norm(trajs[:, :, :2] - N[None, :, :2], axis=2), axis=1)
    j = int(np.argmax(dev)); p, nid = meta[j]
    return {"position": p, "new_token": nid, "deviation_m": float(dev[j]), "score": float(dev[j]),
            "trajectory": trajs[j],
            "perturbed_tokens": [nid if i == p else t for i, t in enumerate(tokens)]}
