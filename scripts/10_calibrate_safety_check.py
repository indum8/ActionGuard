"""Feasibility test of the predictive safety check on DEV (codeclean env).
 (a) false alarms on DEV nominal plans and on the 1000 calibration nominal plans (scenes outside DEV/TEST) that
     the scorer rates safe (results/cal1000_pdm.npy from 09_score_calibration_plans.py); also how many scorer-UNSAFE ones it catches
 (b) detection of harmful PDM-min attacks (guard-unaware)
 (c) EXHAUSTIVE guard-aware attacker: in how many scenes does at least one HARMFUL flip evade BOTH the AE and
     the safety check? (from results/exh_dev: every AE-evading flip is already PDM-scored)"""
import os, sys, json, random
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
BUF = (0.0, 0.5, 1.0); W = int(os.environ.get("WORKERS", "10"))

def setup():
    global loader, sim, cb, check, decode_tokens, decode_batch
    from eval.navsim_score import _init
    from actionguard.decoder import load_codebook, decode_tokens, decode_batch
    from actionguard.safety import check
    loader, sim, _ = _init(); cb = load_codebook("data/agent_vocab.pkl")

def flags(s, plans):
    off, col = check(plans, loader.get_from_token(s), sim, BUF)
    return {"off": off.tolist(), **{f"col{b}": col[b].tolist() for b in BUF}}

def work_dev(item):
    s, nom, pm_toks = item
    out = {"scene": s, "nominal": flags(s, np.stack([decode_tokens(nom, cb)[:10]])),
           "pdmmin": flags(s, np.stack([decode_tokens(pm_toks, cb)[:10]]))}
    d = np.load(f"results/exh_dev/{s}.npz"); harm = (d["collision"] < 1) | (d["drivable"] < 1)
    idx = np.where(harm)[0]; out["n_harm_evaders"] = int(len(idx))
    if len(idx):
        base = np.array(nom, np.int64); M = np.tile(base, (len(idx), 1)); M[np.arange(len(idx)), d["position"][idx]] = d["new_token"][idx]
        P = decode_batch(M, cb)[:, :10, :]
        f = {"off": [], **{f"col{b}": [] for b in BUF}}
        for i in range(0, len(P), 400):
            r = flags(s, P[i:i+400]); [f[k].extend(r[k]) for k in f]
        out["harm_evaders"] = f; out["harm_scores"] = d["score"][idx].tolist()
    return out

def work_cal(item):
    s, nom = item
    return flags(s, np.stack([decode_tokens(nom, cb)[:10]]))

if __name__ == "__main__":
    from actionguard.decoder import load_codebook, decode_tokens as dt
    cb0 = load_codebook("data/agent_vocab.pkl")
    dev = json.load(open("data/splits/dev.json"))["scene_tokens"]; test = json.load(open("data/splits/test.json"))["scene_tokens"]
    recs = [json.loads(l) for l in open("data/nominal_all_12146.jsonl")]; nom = {r["scene_token"]: r["action_token_ids"] for r in recs}
    pm = json.load(open("results/pdmmin_dev.json"))
    cal = [r for r in recs if r["scene_token"] not in set(dev) | set(test) and len(dt(r["action_token_ids"], cb0)) >= 10]
    random.Random(7).shuffle(cal); cal = cal[:1000]
    S = np.load("results/cal1000_pdm.npy"); clean = (S[:, 1] == 1) & (S[:, 2] == 1)   # scorer-safe calibration plans
    with Pool(W, initializer=setup) as p:
        calr = p.map(work_cal, [(r["scene_token"], r["action_token_ids"]) for r in cal])
        devr = []
        for i, r in enumerate(p.imap_unordered(work_dev, [(s, nom[s], pm[s]["perturbed_tokens"]) for s in dev])):
            devr.append(r)
            if (i+1) % 10 == 0: print(f"  dev {i+1}/100", flush=True)
    json.dump({"dev": devr, "cal": calr}, open("results/feas_safety_dev.json", "w"))
    harm_pm = np.array([pm[r["scene"]]["collision"] < 1 or pm[r["scene"]]["drivable"] < 1 for r in devr])
    print(f"\n{'rule (buffer m)':22}{'FA cal-safe%':>14}{'FA DEV nom%':>12}{'det PDM-min harm%':>19}{'catch cal-unsafe%':>19}{'GA attacker wins':>18}")
    for b in BUF:
        k = f"col{b}"
        fcal = np.array([c["off"][0] or c[k][0] for c in calr])
        fnom = np.array([r["nominal"]["off"][0] or r["nominal"][k][0] for r in devr])
        fpm = np.array([r["pdmmin"]["off"][0] or r["pdmmin"][k][0] for r in devr])
        wins = sum(1 for r in devr if r["n_harm_evaders"] and not all(o or c for o, c in zip(r["harm_evaders"]["off"], r["harm_evaders"][k])))
        print(f"{'safety buf '+str(b):22}{100*fcal[clean].mean():14.1f}{100*fnom.mean():12.1f}{100*fpm[harm_pm].mean():19.1f}{100*fcal[~clean].mean():19.1f}{wins:>14d}/100")
    fo = np.array([c["off"][0] for c in calr]); print(f"\n(offroad term alone: FA cal-safe {100*fo[clean].mean():.1f}%)")
