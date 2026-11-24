"""Turn AutoVLA action tokens into an (x, y, heading) trajectory.
Pure numpy, no AutoVLA code. A token's codebook index is (token_id - ACTION_START_ID)."""
import pickle
import numpy as np

ACTION_START_ID = 151665          # tokens 151665..153712 are the 2048 action tokens

def load_codebook(path):
    # codebook is a (2048, 6, 4, 2) array: one little motion segment per token
    with open(path, "rb") as f:
        cb = pickle.load(f)["token_all"]["veh"]
    return np.asarray(cb, dtype=np.float64)

def decode_tokens(token_ids, codebook, action_start_id=ACTION_START_ID):
    idx = [t - action_start_id for t in token_ids]   # token id -> codebook row
    segs = codebook[np.asarray(idx)]                 # (T, 6, 4, 2): one segment per token
    pos = np.zeros(2); head = 0.0; out = []
    for seg in segs:                                 # chain segments, carrying pos + heading
        c, s = np.cos(head), np.sin(head)
        R = np.array([[c, s], [-s, c]])              # rotate local segment into global frame
        glob = (seg.reshape(24, 2) @ R + pos).reshape(6, 4, 2)
        pos  = glob[-1].mean(axis=0)                 # next position = centre of last sub-step
        d    = glob[-1, 0] - glob[-1, 3]             # direction of that last sub-step
        head = np.arctan2(d[1], d[0])                # next heading
        out.append((pos[0], pos[1], head))
    return np.asarray(out)                           # (T, 3): x, y, heading
