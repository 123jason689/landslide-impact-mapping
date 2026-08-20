# How to run Path A (Mean-Teacher SSL)

Notebook: `SSL_prithvi_original.ipynb`.  
Companion: `PROTOCOL.md` (frozen recipe), `PAPER_PATH_A_REWRITE.md` (paper wording).

Models are **not** trained together. Each run is one `(MODEL_NAME, SSL_MODE, SEED)`. You pick that triple in **§0 User settings**, then either train that one run or sweep a list.

Do **not** change the frozen SSL block (`LR`, `WEIGHT_DECAY`, `CONF_THRESHOLD`, `EMA_DECAY`, `EPOCHS_REPORTED`, …). Those keep runs comparable.

---

## 1. Runtime (once per Colab session)

| Need | What to do |
|------|------------|
| GPU | Colab **A100** for paper numbers. T4 is smoke-only. |
| Drive | Keep `SAVE_TO_DRIVE = True` so checkpoints/CSVs survive disconnects. |
| Kaggle | Colab will download [ssl-landlslide-dataset](https://www.kaggle.com/datasets/nathanielalex/ssl-landlslide-dataset) to `/content` (not Drive). |
| Hugging Face | Optional Colab secret `hf_token` (or env `HF_TOKEN`) so Prithvi weights download. Needed for `MODEL_NAME = "prithvi"`. |

Runtime profile is **automatic** after §2 runs (do not set batch size / precision by hand):

| GPU | Precision | Batch | Epochs | Paper? |
|-----|-----------|-------|--------|--------|
| A100 and `SMOKE=False` | bf16, bs=16 | 10 | **Yes** (`reportable=True`) |
| T4, other, or `SMOKE=True` | fp16, small bs, 1 epoch, 8 train batches | **No** |

---

## 2. When to edit what

There is **one** place you edit for almost every experiment: **§0 User settings** (the first code cell). Edit it **before** you run §1–§2, because Drive paths, GPU profile, and run folders are created in §2 from those variables.

| When | Edit §0 | Re-run |
|------|---------|--------|
| Start of a Colab session | Paths + flags once | §0 → §11 in order (Run All is fine) |
| Next **single** model / mode / seed | `MODEL_NAME`, `SSL_MODE`, `SEED` only | §0, then **only §11** (or Run All). Do not need to re-download the dataset. |
| Full matrix unattended | `RUN_BATCH = True` (+ lists) | §0, then §11 |
| Debug pipeline | `SMOKE = True` | Full Run All; **do not** put numbers in the paper |
| Capacity table for the paper footnote | `RUN_CAPACITY_TABLE = True` | §0 then **§10** (no training) |
| New experiment folder | `EXPERIMENT_NAME` | §0 then §2 onward so paths rebuild |

If you change §0 **after** §2 already ran in this kernel, re-run **§2** (paths/GPU) and **§9** is not required unless you changed code. Safest: re-run §0 → §2 → §11.

**Do not re-edit §0 between models if `RUN_BATCH = True`.** The loop overrides `MODEL_NAME` / `SSL_MODE` / `SEED` inside `run_one()`.

---

## 3. Config reference (§0)

### Paths (set once)

```python
GDRIVE_SAVE_FOLDER = "MyDrive/research/icdsg2026"  # under /content/drive/
EXPERIMENT_NAME = "path_a_cas_15pct"
KAGGLE_DATASET_URL = "https://www.kaggle.com/datasets/nathanielalex/ssl-landlslide-dataset"
SAVE_TO_DRIVE = True
RESUME_IF_POSSIBLE = True   # copy Drive last.ckpt back after disconnect
```

Keep `EXPERIMENT_NAME` stable for the paper matrix so `runs_index.csv` stays in one Drive folder.

### Which run (single-run mode)

Used only when `RUN_BATCH = False` (default).

```python
MODEL_NAME = "prithvi"   # see table below
SSL_MODE = "ssl"         # "ssl" or "sup_only"
SEED = 0                 # 0, 1, or 2 for paper repeats
RUN_BATCH = False
SMOKE = False            # True = 1-epoch debug; never report
```

| `MODEL_NAME` | Backbone |
|--------------|----------|
| `prithvi` | Prithvi-EO-v2-300 + UPerNet |
| `unet` | UNet, ResNet-34 ImageNet |
| `deeplabv3plus` | DeepLabV3+, ResNet-50 |
| `fcn` | FCN, ResNet-50 |
| `segformer` | SegFormer `mit_b2` |
| `transunet` | TransUNet R50-ViT-B/16 (vendors weights on first use) |

| `SSL_MODE` | What trains |
|------------|-------------|
| `ssl` | 15% labels + unlabeled Mean-Teacher (needs unlabeled images) |
| `sup_only` | Same 15% labels only; no teacher |

Each combo writes to its own folder:

`landslide_mt_{model}_{ssl|sup_only}_seed{N}/`

Example: `MODEL_NAME="unet"`, `SSL_MODE="ssl"`, `SEED=1` → `landslide_mt_unet_ssl_seed1/`.

### Batch sweep (set once, then leave it)

```python
RUN_BATCH = True
BATCH_MODELS = ["prithvi", "unet", "deeplabv3plus", "fcn", "segformer", "transunet"]
BATCH_MODES = ["ssl", "sup_only"]
SEED_LIST = [0, 1, 2]
```

Loop order: **seed → model → mode**. Finished rows (`status=done` in `runs_index.csv`) are skipped, so you can reconnect and continue.

To train a subset, shrink the lists, for example:

```python
BATCH_MODELS = ["unet"]          # only UNet
BATCH_MODES = ["ssl"]            # skip SupOnly
SEED_LIST = [0]                  # one seed
```

Minimum SupOnly if GPU time is tight: Prithvi + the strongest CV model after SSL (plan default suggestion: `["prithvi", "deeplabv3plus"]`).

### Optional flag

```python
RUN_CAPACITY_TABLE = False   # keep False during training
```

Set `True` only when you want §10 to build all six nets and write `model_capacity.csv`. That cell does **not** train.

### Frozen (do not change for paper runs)

```python
LR = 1.0e-4
WEIGHT_DECAY = 0.1
HEAD_DROPOUT = 0.1
BANDS = ["BLUE", "GREEN", "RED"]
CONF_THRESHOLD = 0.8
EMA_DECAY = 0.99
EPOCHS_REPORTED = 10
```

---

## 4. Cell-by-cell: what you actually click

Run **top to bottom** the first time. After that, only re-run what changed.

| § | Cell | First session | Each new single run | Optional? |
|---|------|---------------|---------------------|-----------|
| **0** | User settings | Edit + run | Edit `MODEL_NAME` / `SSL_MODE` / `SEED` + run | Required |
| **1** | pip install | Run once per runtime | Skip if kernel still alive | Required once |
| **2** | Drive mount, GPU profile, paths | Run (accept Drive prompt) | Re-run if you changed §0 | Required |
| **3** | Checkpoint + CSV helpers | Run | Skip | Required once |
| **4** | Kaggle download + split audit | Run (wait for download) | Skip | Required once; read `dataset_split_audit.json` |
| **5** | Hugging Face login | Run | Skip | Optional unless training Prithvi |
| **6** | Datasets / loaders | Run | Skip | Required once |
| **7** | `build_network` factory | Run | Skip | Required once |
| **8** | LightningModule | Run | Skip | Required once |
| **9** | `run_one` / trainer | Run | Skip | Required once |
| **10** | Params / FLOPs table | Skip unless `RUN_CAPACITY_TABLE=True` | Skip | **Optional** |
| **11** | **Train** | Run (this is the job) | **Run this** | Required to start training |
| **12** | Paper checklist | Read; do not run for training | Skip | Docs only |

**Run All** is correct for a fresh A100 session with either `RUN_BATCH=True` or a single config. Skip §10 unless you turned the capacity flag on.

---

## 5. Two recommended workflows

### A. One model at a time (easiest to watch)

1. A100 runtime. `SMOKE = False`, `RUN_BATCH = False`.
2. Set `MODEL_NAME`, `SSL_MODE`, `SEED`.
3. First time: Run All (or §0–§11). Later: §0 → §2 (if you changed settings) → **§11**.
4. Wait until §11 prints the test row and `status=done` in `runs_index.csv`.
5. Change `MODEL_NAME` (or `SEED` / `SSL_MODE`) in §0 and run §11 again.

Example sequence for UNet SSL, three seeds:

```text
MODEL_NAME="unet", SSL_MODE="ssl", SEED=0  → §11
SEED=1  → §0 then §11
SEED=2  → §0 then §11
```

Then set `SSL_MODE="sup_only"` and repeat seeds if you want the control.

### B. Unattended matrix (overnight)

1. Same as above, but:

```python
RUN_BATCH = True
SMOKE = False
# BATCH_* lists = full paper matrix
```

2. Run All once. Disconnects: reopen Colab, **same** `EXPERIMENT_NAME`, Run All again. Done runs skip.

3. Confirm `GPU_PROFILE` printed `reportable: True` and `a100_reported`. If you landed on T4, stop; those rows will not enter paper summaries.

---

## 6. Optional cells and flags (explicit)

| Thing | Default | When to turn on |
|-------|---------|-----------------|
| §5 HF login | Runs always; no-ops without a token | Add Colab secret `hf_token` before first Prithvi run |
| §10 capacity table | Off (`RUN_CAPACITY_TABLE=False`) | Once, after or before the matrix, for the paper footnote. Not iso-FLOP. |
| `SMOKE=True` | Off | Wiring check on T4 or a short A100 probe. Discard numbers. |
| `RESUME_IF_POSSIBLE=False` | On | Only if you want a **fresh** start and will delete/ignore existing `last.ckpt` |
| `SAVE_TO_DRIVE=False` | On | Local debug only; you will lose ckpts on Colab recycle |
| §12 checklist | Markdown | After you have `summary_mean_std.csv`, while rewriting the paper |

---

## 7. After a run — where to look

On Drive: `/content/drive/{GDRIVE_SAVE_FOLDER}/{EXPERIMENT_NAME}/`

| File | Use |
|------|-----|
| `runs_index.csv` | Which `(model, mode, seed)` finished |
| `summary_mean_std.csv` | Paper table: mean±std test IoU/F1, **A100 / reportable only** |
| `benchmarks.csv` | Per-run test numbers |
| `dataset_split_audit.json` | Confirm train/val/test geography vs §III of the paper |
| `landslide_mt_…/checkpoints/` | `last.ckpt`, `best-*.ckpt` |
| `landslide_mt_…/logs/training_log.csv` | Epoch curves |
| `landslide_mt_…/logs/test_results.csv` | That run’s test IoU/F1/precision/recall |

Primary metrics: **class-1 IoU and F1**, not pixel accuracy.

---

## 8. Paper matrix (what “done” means)

| Arm | Count |
|-----|--------|
| SSL, 6 models × seeds 0,1,2 | **18** (required) |
| SupOnly | Prefer all 6 × 3 seeds; minimum Prithvi + strongest CV × 3 |

T4 / `SMOKE` rows must not appear in tables (`reportable=False` is filtered out of `summary_mean_std.csv`).

---

## 9. Common mistakes

- Changing `MODEL_NAME` but forgetting `RUN_BATCH=False`, then accidentally sweeping everything.
- Training on T4 and copying IoU into the paper.
- Editing `EMA_DECAY` / `CONF_THRESHOLD` / epochs “just for this model” — that breaks the shared recipe.
- Re-running §11 for a combo already `status=done` with `RUN_BATCH=True` — it will **skip**. To redo, remove that row from `runs_index.csv` (and preferably the run folder).
- Empty unlabeled folder with `SSL_MODE="ssl"` — the notebook **raises** instead of silently switching to supervised.
