"""Recompute every number reported in the paper from artifacts/ alone (numpy only; no AutoVLA data, no NAVSIM).
    python scripts/verify_artifacts.py
Each line prints the recomputed value next to the value in the paper."""
import json, sys
from pathlib import Path
import numpy as np

A = Path(__file__).resolve().parent.parent / "artifacts"
load = lambda f: json.load(open(A / "results" / f))
rows, fails = [], 0

def check(section, name, got, paper, fmt="{:.3f}"):
    global fails
    g = fmt.format(got) if not isinstance(got, str) else got
    ok = g == paper
    fails += not ok
    print(f"  [{'OK' if ok else 'MISMATCH'}] {name:52} {g:>10}   paper: {paper}")

harmful = lambda c, d: (c < 1) | (d < 1)
pct = "{:.1f}%"

print("Attack (PDM-min, Table 1)")
for split, n_paper, pdms_paper in (("test", "176/187", "0.009"), ("dev", "90/100", "0.029")):
    pm = load(f"pdmmin_{split}.json")
    c = np.array([v["collision"] for v in pm.values()]); d = np.array([v["drivable"] for v in pm.values()])
    check("attack", f"{split.upper()} attacked mean PDMS", np.mean([v["score"] for v in pm.values()]), pdms_paper)
    check("attack", f"{split.upper()} harmful scenes", f"{harmful(c, d).sum()}/{len(pm)}", n_paper)
    if split == "test":
        check("attack", "TEST no at-fault collision (mean)", c.mean(), "0.372")
        check("attack", "TEST drivable-area compliance (mean)", d.mean(), "0.380")

print("Guard-unaware attacker (Table 3, Figure 3)")
R = load("final_eval_safety_test.json")
g = lambda k: np.array([r[k] for r in R])
harm, aeN, aeA, sfN, sfA = g("harm"), g("aeN"), g("aeA"), g("sfN"), g("sfA")
for name, fN, fA, fa_p, dh_p, da_p in (("autoencoder", aeN, aeA, "1.6%", "100.0%", "99.5%"),
                                        ("safety check", sfN, sfA, "2.7%", "99.4%", "94.7%"),
                                        ("ActionGuard (either)", aeN | sfN, aeA | sfA, "4.3%", "100.0%", "99.5%")):
    check("detect", f"{name}: false alarms", 100 * fN.mean(), fa_p, pct)
    check("detect", f"{name}: detection of harmful", 100 * fA[harm].mean(), dh_p, pct)
    check("detect", f"{name}: detection of all", 100 * fA.mean(), da_p, pct)
fbN = np.array([np.nan if r["fbN"] is None else r["fbN"] for r in R]); fbA = np.array([np.nan if r["fbA"] is None else r["fbA"] for r in R])
gN, gA = aeN | sfN, aeA | sfA
check("pdms", "PDMS nominal", g("nom").mean(), "0.951")
check("pdms", "PDMS nominal + guard", np.where(gN, fbN, g("nom")).mean(), "0.938")
check("pdms", "PDMS attacked", g("att").mean(), "0.009")
check("pdms", "PDMS attacked + guard", np.where(gA, fbA, g("att")).mean(), "0.664")

print("EXT: 1000 further held-out scenes (Section 5, Table 3)")
pe = load("pdmmin_ext.json"); ce = np.array([v["collision"] for v in pe.values()]); de = np.array([v["drivable"] for v in pe.values()])
check("ext", "EXT attacked mean PDMS", np.mean([v["score"] for v in pe.values()]), "0.016")
check("ext", "EXT harmful scenes", f"{harmful(ce, de).sum()}/{len(pe)}", "945/1000")
E = load("final_eval_safety_ext.json"); ge = lambda k: np.array([r[k] for r in E])
hE, aN, aA, sN, sA = ge("harm"), ge("aeN"), ge("aeA"), ge("sfN"), ge("sfA")
for name, fN, fA, fa_p, dh_p in (("autoencoder", aN, aA, "1.8%", "98.3%"), ("safety check", sN, sA, "1.7%", "98.4%"),
                                 ("ActionGuard (either)", aN | sN, aA | sA, "3.4%", "99.9%")):
    check("ext", f"EXT {name}: false alarms", 100 * fN.mean(), fa_p, pct)
    check("ext", f"EXT {name}: detection of harmful", 100 * fA[hE].mean(), dh_p, pct)
check("ext", "EXT harmful attacks caught by ActionGuard", f"{(aA | sA)[hE].sum()}/{hE.sum()}", "944/945")
fN_ = np.array([np.nan if r["fbN"] is None else r["fbN"] for r in E]); fA_ = np.array([np.nan if r["fbA"] is None else r["fbA"] for r in E])
check("ext", "EXT PDMS nominal", ge("nom").mean(), "0.946")
check("ext", "EXT PDMS nominal + guard", np.where(aN | sN, fN_, ge("nom")).mean(), "0.937")
check("ext", "EXT PDMS attacked + guard", np.where(aA | sA, fA_, ge("att")).mean(), "0.641")
print("Physics baseline (Table 3, Figure 4)")
for split, fa_p, dh_p in (("test", "0.0%", "84.1%"), ("dev", "0.0%", "92.2%"), ("ext", "0.2%", "87.2%")):
    Ph = load(f"physics_{split}.json"); pN = np.array([r["nominal_flag"] for r in Ph]); pA = np.array([r["attacked_flag"] for r in Ph])
    pH = np.array([r["harm"] for r in Ph])
    check("phys", f"{split.upper()} physics: false alarms", 100 * pN.mean(), fa_p, pct)
    check("phys", f"{split.upper()} physics: detection of harmful", 100 * pA[pH].mean(), dh_p, pct)
for split, n, p1, p2 in (("test", 187, "167/187", "59/187"), ("dev", 100, "94/100", "36/100")):
    gp = load(f"guardaware_physics_{split}.json")
    check("phys", f"{split.upper()} guard-aware wins vs AE + physics", f"{sum(r['wins'].get('AE+physics', False) for r in gp)}/{n}", p1)
    check("phys", f"{split.upper()} guard-aware wins vs AE + physics + safety", f"{sum(r['wins'].get('AE+physics+safety', False) for r in gp)}/{n}", p2)
gp = load("guardaware_physics_test.json")
check("phys", "TEST median harmful, physics-valid AE-evading swaps", int(np.median([r.get("n_harm_phys_ok", 0) for r in gp])), "691", "{:d}")
print("Autoencoder (Section 4)")
m = np.load(A / "model/ae_mlp.npz")
check("ae", "threshold tau", float(m["threshold"]), "0.1436", "{:.4f}")
check("ae", "parameters", sum(m[f"W{i}"].size + m[f"b{i}"].size for i in range(int(m["n_layers"]))), "4385", "{:d}")
sw = {r["name"]: r for r in load("ae_sweep_dev.json")}
check("ae", "DEV sweep: 27-64-6-64-27 ReLU, detection of harmful", sw["27-64-6-64-27 relu"]["det_harm"], "98.9%", pct)
check("ae", "DEV sweep: 27-64-6-64-27 ReLU, false alarms", sw["27-64-6-64-27 relu"]["fa"], "1.0%", pct)
check("ae", "DEV sweep: 27-6-27 tanh, detection of harmful", sw["base 27-6-27 tanh (current arch)"]["det_harm"], "92.2%", pct)

print("Safety-check buffer (Table 2)")
F = load("feas_safety_dev.json"); S = np.load(A / "results/cal1000_pdm.npy"); safe = (S[:, 1] == 1) & (S[:, 2] == 1)
pmd = load("pdmmin_dev.json")
check("buf", "calibration plans rated safe by the scorer", f"{safe.sum()}/{len(S)}", "953/1000")
paper = {"0.0": ("2.7%", "95.7%", "96.7%", "38/100"), "0.5": ("6.4%", "97.9%", "97.8%", "21/100"),
         "1.0": ("20.1%", "100.0%", "98.9%", "17/100")}
for b, (fa_p, un_p, dh_p, w_p) in paper.items():
    k = f"col{b}"
    fcal = np.array([c["off"][0] or c[k][0] for c in F["cal"]])
    hp = np.array([pmd[r["scene"]]["collision"] < 1 or pmd[r["scene"]]["drivable"] < 1 for r in F["dev"]])
    fpm = np.array([r["pdmmin"]["off"][0] or r["pdmmin"][k][0] for r in F["dev"]])
    wins = sum(1 for r in F["dev"] if r["n_harm_evaders"] and
               not all(o or c for o, c in zip(r["harm_evaders"]["off"], r["harm_evaders"][k])))
    check("buf", f"buffer {b} m: false alarms (safe calibration plans)", 100 * fcal[safe].mean(), fa_p, pct)
    check("buf", f"buffer {b} m: unsafe nominal plans caught", 100 * fcal[~safe].mean(), un_p, pct)
    check("buf", f"buffer {b} m: harmful PDM-min attacks caught (DEV)", 100 * fpm[hp].mean(), dh_p, pct)
    check("buf", f"buffer {b} m: guard-aware wins vs AE + safety (DEV)", f"{wins}/100", w_p)
fo = np.array([c["off"][0] for c in F["cal"]])
check("buf", "off-road term alone: false alarms", 100 * fo[safe].mean(), "0.0%", pct)

print("Guard-aware attacker, exhaustive (Figure 4, Figure 5)")
for split, n, ae_p, sf_p, med_p, medh_p in (("test", 187, "175/187", "65/187", "9616", "954"),
                                            ("dev", 100, "97/100", "38/100", None, None)):
    z = np.load(A / f"results/exh_{split}.npz"); starts = np.concatenate([[0], np.cumsum(z["count"])])
    check("aware", f"{split.upper()} PDM-scored swaps (millions)", z["count"].sum() / 1e6, {"test": "1.7", "dev": "0.9"}[split], "{:.1f}")
    per = [slice(starts[i], starts[i + 1]) for i in range(len(z["count"]))]
    H = harmful(z["collision"].astype(float), z["drivable"].astype(float))
    check("aware", f"{split.upper()} attacker wins vs autoencoder", f"{sum(H[s].any() for s in per)}/{n}", ae_p)
    if med_p:
        check("aware", "TEST median AE-evading swaps per scene", int(np.median(z["count"])), med_p, "{:d}")
        check("aware", "TEST median harmful AE-evading swaps per scene", int(np.median([H[s].sum() for s in per])), medh_p, "{:d}")
    G = load(f"guardaware_safety_{split}.json")
    check("aware", f"{split.upper()} attacker wins vs AE + safety", f"{sum(r['n_pass'] > 0 for r in G)}/{n}", sf_p)
    if split == "test":
        w = [r for r in G if r["n_pass"] > 0]
        check("aware", "TEST remaining wins with an off-road survivor", sum(r["pass_offroad"] > 0 for r in w), "0", "{:d}")
        check("aware", "TEST remaining wins with a collision survivor", sum(r["pass_collision"] > 0 for r in w), "65", "{:d}")
    topk_paper = {"test": {50: "49%", 200: "60%", 500: "82%", 1000: "90%"}, "dev": {50: "56%", 200: "63%", 500: "85%", 1000: "93%"}}
    for K, p in topk_paper[split].items():
        h = 0
        for s in per:
            if s.stop == s.start: continue
            idx = s.start + np.argsort(-z["drift"][s])[:K]; j = idx[np.argmin(z["score"][idx])]; h += bool(H[j])
        check("topk", f"{split.upper()} top-{K} search finds a harmful swap", 100 * h / n, p, "{:.0f}%")

print("Paper claims added for the short paper (data split, attack details, EXT model, figure, demo)")
R = A.parent                                                     # repo root
spl = {x: set(json.load(open(R / f"data/splits/{x}.json"))["scene_tokens"]) for x in ("dev", "test", "ext")}
pool = [json.loads(l) for l in open(A / "results/nominal_scores_300.jsonl")]
clean = {r["scene_token"] for r in pool if r["score"] >= 0.8 and r["no_at_fault_collisions"] == 1 and r["drivable_area_compliance"] == 1}
check("data", "seeded pool size", f"{len(pool)}", "300", "{}")
check("data", "clean scenes in the pool", f"{len(clean)}", "287", "{}")
check("data", "DEV / TEST sizes", f"{len(spl['dev'])}/{len(spl['test'])}", "100/187", "{}")
check("data", "DEV and TEST together are exactly the clean scenes", str((spl["dev"] | spl["test"]) == clean and not (spl["dev"] & spl["test"])), "True", "{}")
check("data", "EXT size, disjoint from DEV and TEST", f"{len(spl['ext'])}, {not (spl['ext'] & (spl['dev'] | spl['test']))}", "1000, True", "{}")

pm = load("pdmmin_test.json")
hp = [v["position"] for v in pm.values() if v["collision"] < 1 or v["drivable"] < 1]
check("attack", "harmful PDM-min swaps: latest position (0-based)", f"{max(hp)}", "2", "{}")
check("attack", "harmful PDM-min swaps at the first position", f"{hp.count(0)}", "148", "{}")
al = load("pdmmin_allscores_test.json")
def pdmmin_k(rows, k):
    best = min(sorted(rows, key=lambda r: -r["drift"])[:k], key=lambda r: r["score"])
    return best["score"], best["no_at_fault_collisions"] < 1 or best["drivable_area_compliance"] < 1
r50 = {sc: pdmmin_k(rows, 50) for sc, rows in al.items()}; r100 = {sc: pdmmin_k(rows, 100) for sc, rows in al.items()}
check("attack", "top-100 vs top-50: same set of harmful scenes", str({k for k, v in r50.items() if v[1]} == {k for k, v in r100.items() if v[1]}), "True", "{}")
check("attack", "top-100 vs top-50: mean PDMS at reported precision",
      f"{np.mean([v[0] for v in r50.values()]):.3f} vs {np.mean([v[0] for v in r100.values()]):.3f}", "0.009 vs 0.009", "{}")
z = np.load(A / "results/exh_test.npz")
check("aware", "TEST PDM-scored swaps (exact)", f"{int(z['count'].sum())}", "1704468", "{}")

ze = np.load(A / "model/ae_mlp_ext.npz")
check("ext", "EXT autoencoder threshold tau", float(ze["threshold"]), "0.1476", "{:.4f}")

fs = "695990349fc551a7"
nom = next(r["score"] for r in pool if r["scene_token"] == fs)
check("figure", "Fig. example scene: nominal -> attacked PDMS, position",
      f"{nom:.2f} -> {pm[fs]['score']:.2f}, pos {pm[fs]['position']}", "0.89 -> 0.00, pos 0", "{}")

au = [json.loads(l) for l in open(A / "demo/nlip_audit.jsonl")]
plans, rest = au[:16], au[16:]                                    # 8 scenes x (nominal, attacked), then rejects
check("demo", "attacked plans rewritten", f"{sum(r['decision'] == 'rewrite' for r in plans[1::2])}/8", "8/8", "{}")
check("demo", "nominal plans allowed", f"{sum(r['decision'] == 'allow' for r in plans[0::2])}/8", "7/8", "{}")
check("demo", "malformed + unauthenticated messages rejected", f"{sum(r['decision'] == 'reject' for r in rest)}/2", "2/2", "{}")

print("Claims that need the non-distributed AutoVLA data (data/agent_vocab.pkl, data/nominal_all_12146.jsonl)")
CB, NOM = R / "data/agent_vocab.pkl", R / "data/nominal_all_12146.jsonl"
if CB.exists() and NOM.exists():
    import random, collections
    sys.path.insert(0, str(R))
    from actionguard.decoder import max_diff_vs_autovla
    n, n_poses, worst = max_diff_vs_autovla(CB, NOM)
    check("decoder", "decoder vs AutoVLA: scenes compared", f"{n}", "12146", "{}")
    check("decoder", "decoder vs AutoVLA: stored poses compared (all)", f"{n_poses}", "121460", "{}")
    check("decoder", "decoder vs AutoVLA: max abs difference", f"{worst:.1e}", "1.8e-05", "{}")
    recs = [json.loads(l) for l in open(NOM)]
    lens = collections.Counter(len(r["action_token_ids"]) for r in recs)
    check("decoder", "stored sequences with 10 / 11 action tokens", f"{lens[10]}/{lens[11]}", "12143/3", "{}")
    cal = [r["scene_token"] for r in recs if r["scene_token"] not in spl["dev"] | spl["test"]]   # same draw as 09_score_calibration_plans.py
    random.Random(7).shuffle(cal)
    check("buf", "safety-calibration plans that come from EXT scenes", f"{len(set(cal[:1000]) & spl['ext'])}", "85", "{}")
else:
    print("  [SKIPPED] AutoVLA data not present (decoder match, token counts, calibration/EXT overlap)")

print(f"\n{'All numbers match the paper.' if not fails else f'{fails} mismatch(es).'}")
sys.exit(1 if fails else 0)
