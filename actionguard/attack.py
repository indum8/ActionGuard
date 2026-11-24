"""Strongest one-token perturbation at the action-token control point.
Flip ONE token to another valid token; keep the change that pushes the decoded
trajectory farthest from nominal (a UADA-style untargeted attack)."""
import numpy as np
from .decode import decode_tokens, ACTION_START_ID

def strongest_one_token_attack(tokens, codebook, positions=range(6),
                               action_start_id=ACTION_START_ID):
    nominal = decode_tokens(tokens, codebook)
    n_bins = codebook.shape[0]
    best = None                                   # (deviation, position, new_token_id, traj)
    for p in positions:                           # which token to change
        for b in range(n_bins):                   # change it to each valid token
            new_id = action_start_id + b
            if new_id == tokens[p]:
                continue
            pert = list(tokens); pert[p] = new_id
            traj = decode_tokens(pert, codebook)
            dev  = float(np.mean(np.linalg.norm(traj[:, :2] - nominal[:, :2], axis=1)))
            if best is None or dev > best[0]:
                best = (dev, p, new_id, traj)
    dev, p, new_id, traj = best
    return {"position": p, "new_token": new_id, "deviation_m": dev,
            "perturbed_tokens": [new_id if i == p else t for i, t in enumerate(tokens)],
            "trajectory": traj}
