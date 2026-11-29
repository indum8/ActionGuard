# Setting up the AutoVLA + NAVSIM benchmark

ActionGuard's experiments need three inputs that are **not** in this repository:

| input | what it is | size | why it is not included |
|---|---|---|---|
| `data/agent_vocab.pkl` | AutoVLA's 2048-entry action codebook | 1.2 MB | part of AutoVLA (Academic Software License, academic non-commercial use) |
| `data/nominal_all_12146.jsonl` | AutoVLA's action tokens for all 12,146 `navtest` scenes | 9.7 MB | produced by running the AutoVLA checkpoint (same license) |
| NAVSIM `navtest` metric cache + nuPlan maps | everything the official PDM scorer needs per scene | 3.1 GB + 2.7 GB | generated from OpenScene / nuPlan data under their own terms |

`data/splits/` (DEV and TEST scene lists) *is* versioned. Everything else is rebuilt with the steps below.
Steps 1, 2, 4 and 5 run on CPU. Only step 3 (capturing tokens) needs a GPU.

**Which steps do you need?**

| goal | steps |
|---|---|
| run the tests, the decoder, the attack shortlist, train the autoencoder | 1 |
| PDM scoring, safety check, every reported number | 1, 2, 4, 5 (+ step 3, or use a token file you already have) |
| regenerate AutoVLA's tokens from scratch | all |

---

## 1. Codebook (from AutoVLA's public repository)

```bash
git clone https://github.com/ucla-mobility/AutoVLA.git     # we used commit ba34eed ("checkpoint release")
cp AutoVLA/codebook_cache/agent_vocab.pkl ActionGuard/data/agent_vocab.pkl
```

Expected SHA-256: `e6bf8eff32497eaefca66f488dda1edefe97ed2696d1d23c01839dc27422408e`.

## 2. NAVSIM devkit and the navsim environment

AutoVLA ships NAVSIM 1.1.0 in `AutoVLA/navsim`. Create the scoring environment and install it from there:

```bash
conda env create -f ActionGuard/env/navsim.yml     # python 3.9, numpy 1.26.4 (keep it pinned)
conda activate autovla_codeclean
pip install -e AutoVLA/navsim
```

The second environment (`env/actionguard.yml`, jax 0.6.2) is only for training and figures; see the main README.

## 3. Capture AutoVLA's action tokens (GPU; optional if you already have the token file)

AutoVLA's own NAVSIM evaluation produces the trajectories; two small additions make it also save the tokens.

1. **Checkpoint and backbone.** Download the AutoVLA checkpoint (`AutoVLA_PDMS_89.ckpt`) from
   <https://huggingface.co/Zewei-Zhou/AutoVLA> and the Qwen2.5-VL-3B backbone with
   `bash scripts/download_qwen.sh` (inside `AutoVLA/`).
2. **Inputs.** Download the `navtest` data (step 4) and preprocess it into per-scene JSON files without CoT
   (`navtest_nocot`) as described in AutoVLA's README ("Dataset Preprocessing → nuPlan").
3. **Patch 1:** `AutoVLA/models/autovla.py`, in `predict()`, right after the action tokens are extracted:
   ```python
   actions_tokens = outputs_trimmed[outputs_trimmed >= self.action_start_id]
   self.last_action_token_ids = actions_tokens.tolist()        # <- added
   ```
4. **Patch 2:** `AutoVLA/navsim/navsim/planning/script/run_pdm_score_cot.py`: evaluate all scenes and append one
   JSON line per scene after `agent.compute_trajectory(...)`:
   ```python
   tokens_to_evaluate = sorted(set(scene_loader.tokens) & set(metric_cache_loader.tokens))   # all 12,146
   capture_path = Path("actionguard_artifacts/token_capture/nominal_all_12146.jsonl")
   ...
   record = {"scene_token": token,
             "action_token_ids": agent.autovla.last_action_token_ids,
             "trajectory": trajectory.poses.tolist()}
   with capture_path.open("a", encoding="utf-8") as f:
       json.dump(record, f); f.write("\n")
   ```
5. **Run** AutoVLA's evaluation script with `TRAIN_TEST_SPLIT=navtest`, your checkpoint, metric cache and JSON
   paths: `bash navsim/scripts/evaluation/run_autovla_agent_pdm_score_evaluation.sh`.
6. Copy the result to `ActionGuard/data/nominal_all_12146.jsonl`.

Our file's SHA-256 is `41070e429402679aac704f20e9b2e4aa82e853773d151168c37c16d13455a72d`. AutoVLA decodes with
sampling at temperature 0.01, which is near-greedy, so a fresh capture should match ours in almost every scene
but is not guaranteed to be byte-identical. The `trajectory` field lets the tests confirm that our decoder
reproduces AutoVLA's decoding of whatever tokens you captured.

## 4. nuPlan maps and the `navtest` metric cache

From inside `AutoVLA/` (paths follow AutoVLA's and NAVSIM's layout):

```bash
bash navsim/download/download_maps.sh     # nuPlan maps v1.1 -> dataset/nuplan/maps
bash navsim/download/download_test.sh     # OpenScene test split logs (+ camera blobs, needed only for step 3)
```

Then build the metric cache for the `navtest` split. In `navsim/scripts/evaluation/run_metric_caching.sh`, set

```bash
TRAIN_TEST_SPLIT=navtest
CACHE_PATH=./dataset/nuplan/navtest_metric_cache
```

and run it (with `OPENSCENE_DATA_ROOT` and `NUPLAN_MAPS_ROOT` pointing at your `dataset/nuplan`). The result
holds 12,146 `metric_cache.pkl` files (about 3.1 GB) plus `metadata/navtest_metric_cache_metadata_node_0.csv`.
See NAVSIM's install guide for details: <https://github.com/autonomousvision/navsim/blob/main/docs/install.md>.

## 5. Point ActionGuard at the benchmark

Copy `env/env.sh.example`, set `VB_ROOT` and source it in the navsim environment:

```bash
cp env/env.sh.example env.sh      # edit VB_ROOT
conda activate autovla_codeclean && source env.sh
```

`VB_ROOT` must be the directory that **contains** `dataset/`: the metric-cache index stores paths relative to it
(`dataset/nuplan/navtest_metric_cache/...`), and `eval/navsim_score.py` resolves them against `VB_ROOT`.

## 6. Check the setup

```bash
python scripts/check_setup.py
```

It checks the codebook and token checksums, that the decoder reproduces AutoVLA's own trajectories, the
metric-cache index, and that one TEST scene scores exactly as in our runs (PDMS 0.8394). If everything passes,
every command in the README's "Reproducing every number" table will run.
