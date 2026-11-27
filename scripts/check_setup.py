"""Check that the AutoVLA + NAVSIM benchmark is set up like ours (docs/BENCHMARK_SETUP.md).
Run from the repo root. Data checks work in any env; the scorer check needs the navsim env with env.sh sourced.
    python scripts/check_setup.py"""
import os, sys, json, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CODEBOOK, TOKENS = Path("data/agent_vocab.pkl"), Path("data/nominal_all_12146.jsonl")
SHA = {CODEBOOK: "e6bf8eff32497eaefca66f488dda1edefe97ed2696d1d23c01839dc27422408e",
       TOKENS: "41070e429402679aac704f20e9b2e4aa82e853773d151168c37c16d13455a72d"}
REF_SCENE, REF_PDMS = "230b5f3fb3f157fe", 0.8393979940541284      # first TEST scene, nominal plan, from our runs
results = []

def report(name, ok, detail=""):
    results.append(ok); print(f"[{'PASS' if ok else 'FAIL' if ok is False else 'SKIP'}] {name}" + (f": {detail}" if detail else ""))

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

# 1. data files
for p in (CODEBOOK, TOKENS):
    if not p.exists():
        report(f"{p} present", False, "missing (see docs/BENCHMARK_SETUP.md)"); continue
    same = sha256(p) == SHA[p]
    if p == CODEBOOK: report("codebook matches AutoVLA's (SHA-256)", same)
    else: report("token file identical to ours (SHA-256)", same or None,
                 "" if same else "differs: fine for a fresh capture, but numbers may differ slightly from the paper")
for p in ("data/splits/dev.json", "data/splits/test.json"):
    report(f"{p} present", Path(p).exists())

# 2. decoder reproduces AutoVLA's own decoding of the captured tokens
if CODEBOOK.exists() and TOKENS.exists():
    from actionguard.decode import load_codebook, decode_tokens
    cb = load_codebook(CODEBOOK); n = 0; worst = 0.0
    with open(TOKENS) as f:
        for line in f:
            r = json.loads(line); n += 1
            if n <= 500:
                worst = max(worst, np.abs(decode_tokens(r["action_token_ids"], cb)[:10] - np.array(r["trajectory"])[:10]).max())
    report("token file covers all navtest scenes", n == 12146, f"{n} records")
    report("decoder matches AutoVLA's trajectories (500 scenes)", worst < 1e-4, f"max diff {worst:.1e}")

# 3. benchmark environment and scorer
need = ("VB_ROOT", "METRIC_CACHE_PATH", "NUPLAN_MAPS_ROOT")
missing = [v for v in need if v not in os.environ]
if missing:
    report("benchmark env vars", None, f"{', '.join(missing)} not set: source env.sh in the navsim env to check the scorer")
else:
    mc = Path(os.environ["METRIC_CACHE_PATH"]); meta = list((mc / "metadata").glob("*.csv"))
    report("metric cache index found", bool(meta), str(mc / "metadata"))
    if meta:
        rows = sum(1 for _ in open(meta[0])) - 1
        report("metric cache covers navtest", rows == 12146, f"{rows} scenes")
        first = Path(os.environ["VB_ROOT"]) / open(meta[0]).readlines()[1].strip()
        report("metric-cache paths resolve under VB_ROOT", first.exists(), str(first))
    report("nuPlan maps found", Path(os.environ["NUPLAN_MAPS_ROOT"]).exists(), os.environ["NUPLAN_MAPS_ROOT"])
    try:
        from eval.pdm_lib import score_poses
        tok = next(json.loads(l) for l in open(TOKENS) if REF_SCENE in l)["action_token_ids"]
        s = score_poses(REF_SCENE, decode_tokens(tok, cb)[:10])["score"]
        report("official PDM scorer reproduces our score", abs(s - REF_PDMS) < 1e-6, f"scene {REF_SCENE}: {s:.4f} (ours {REF_PDMS:.4f})")
    except Exception as e:
        report("official PDM scorer runs", False, f"{type(e).__name__}: {e}")

fails = sum(r is False for r in results)
print(f"\n{'All checks passed.' if not fails else f'{fails} check(s) failed.'}")
sys.exit(1 if fails else 0)
