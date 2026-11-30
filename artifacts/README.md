# Evaluation artifacts

Everything needed to check the paper's numbers without AutoVLA or NAVSIM:

```bash
python scripts/verify_artifacts.py      # numpy only, about a minute; recomputes every reported number
                                        # (decoder/token-count checks need AutoVLA's data/ and are skipped without it)
```

Generated from `results/` by `scripts/20_export_artifacts.py`. AutoVLA's token sequences are removed
(AutoVLA is under an academic license; see [docs/BENCHMARK_SETUP.md](../docs/BENCHMARK_SETUP.md)). Every file
keeps scene ids, swapped positions, replacement token ids and all scores.

| file | contents | paper |
|---|---|---|
| `model/ae_mlp_ext.npz` | the same recipe retrained without the 1000 EXT scenes (threshold 0.1476), used only on EXT | §4, Table 3 |
| `model/ae_mlp.npz` | trained motion autoencoder (27-64-6-64-27 ReLU, weights, normalization, threshold 0.1436); load with `actionguard.autoencoder.MLPAEDetector.load` | §2 |
| `results/ae_sweep_dev.json` | DEV comparison of 10 autoencoder variants | supporting (architecture choice) |
| `results/pdmmin_{dev,test}.json` | PDM-min attack per scene: chosen position and token, PDM score and sub-scores | Table 2, §5 |
| `results/pdmmin_allscores_{dev,test}.json` | every shortlisted swap per scene (top 100 by drift on TEST, top 50 on DEV) with drift and PDM sub-scores | §4 |
| `results/nominal_scores_300.jsonl` | PDM scores of AutoVLA's nominal plans for the 300-scene pool (source of the DEV/TEST splits) | §4 |
| `results/cal1000_pdm.npy` | PDM scores of 1000 calibration plans (scorer-safe vs unsafe) | §4 |
| `results/feas_safety_dev.json` | safety-check flags (buffers 0 / 0.5 / 1 m) on calibration plans, DEV nominal and attacked plans, and the harmful guard-evading swaps | §4 |
| `results/final_eval_safety_ext.json`, `results/pdmmin_ext.json`, `results/pdmmin_allscores_ext.json`, `results/nominal_ext.jsonl` | the same evaluation on the EXT split (1000 further held-out scenes, `data/splits/ext.json`) | §4, §5, Table 3 |
| `results/final_eval_safety_test.json` | TEST per scene: autoencoder and safety-check flags for nominal and attacked plans, PDMS with and without the fallback | Table 3, Figure 3 |
| `results/exh_{dev,test}.npz` | exhaustive guard-aware attack: every autoencoder-evading swap per scene (position, token, drift, AE error, PDM score, collision, drivable); `count` gives swaps per scene in `scene` order | §4, §5, Figures 2d, 4 |
| `results/guardaware_safety_{dev,test}.json` | per scene: harmful evading swaps and how many also pass the safety check | Figures 2d, 4 |
| `results/physics_{dev,test,ext}.json`, `results/guardaware_physics_{dev,test}.json` | physics baseline: flags on nominal and attacked plans; guard-aware wins vs AE + physics (+ safety) | Table 3, Figure 4 |
| `demo/nlip_demo_transcript.txt`, `demo/nlip_audit.jsonl` | recorded end-to-end run of the NLIP monitor over TLS with planner authentication, and its audit log | §3, §5 |
| `figures/` | the paper's figures: `fig_scenarios` (`scripts/22_fig_scenarios.py`), `fig_recovery` and `fig_guardaware` (`scripts/18_make_figures.py`); supporting: `fig_example`, `fig_topk`, `fig_guardaware_dev`. The architecture figure is `docs/architecture.png` | Figures 1–4 |
