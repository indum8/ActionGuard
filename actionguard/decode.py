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


def decode_batch(token_matrix, codebook, action_start_id=ACTION_START_ID):
    """Vectorized decode of B token sequences at once: (B, L) ints -> (B, L, 3).
    Identical to decode_tokens per row, batched over B for speed."""
    idx = np.asarray(token_matrix, dtype=np.int64) - action_start_id
    B, L = idx.shape
    segs = codebook[idx]
    pos = np.zeros((B, 2)); head = np.zeros(B); out = np.empty((B, L, 3))
    for k in range(L):
        c = np.cos(head); s = np.sin(head)
        R = np.empty((B, 2, 2))
        R[:, 0, 0] = c; R[:, 0, 1] = s; R[:, 1, 0] = -s; R[:, 1, 1] = c
        seg = segs[:, k].reshape(B, 24, 2)
        glob = (seg @ R + pos[:, None, :]).reshape(B, 6, 4, 2)
        last = glob[:, -1]
        pos = last.mean(axis=1)
        d = last[:, 0] - last[:, 3]
        head = np.arctan2(d[:, 1], d[:, 0])
        out[:, k, 0] = pos[:, 0]; out[:, k, 1] = pos[:, 1]; out[:, k, 2] = head
    return out


def max_diff_vs_autovla(codebook_path, nominal_path):
    """Compare decode_tokens with AutoVLA's own decoded trajectories on EVERY scene in nominal_path and
    EVERY pose AutoVLA stored (x, y in meters, heading in radians; AutoVLA stores 10 poses per scene).
    Returns (number of scenes, number of poses compared, max abs component-wise difference)."""
    import json
    cb = load_codebook(codebook_path)
    n, n_poses, worst = 0, 0, 0.0
    with open(nominal_path) as f:
        for line in f:
            r = json.loads(line)
            ref = np.asarray(r["trajectory"])
            ours = decode_tokens(r["action_token_ids"], cb)
            m = min(len(ours), len(ref))
            worst = max(worst, float(np.abs(ours[:m] - ref[:m]).max()))
            n += 1; n_poses += m
    return n, n_poses, worst
