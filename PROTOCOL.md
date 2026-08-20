# Path A protocol (Colab + Drive)

## Runtime
- Google Colab **A100** for reported runs; T4/`SMOKE=True` for debug only (never paper tables).
- Single-GPU only (no torchrun/DDP).

## User config (notebook top)
Set `GDRIVE_SAVE_FOLDER`, `EXPERIMENT_NAME`, `MODEL_NAME`, `SSL_MODE`, `SEED` / `SEED_LIST`, `RUN_BATCH`.

## Paths
| Role | Path |
|------|------|
| Dataset | `/content/ssl-landlslide-dataset` (not on Drive) |
| Local train I/O | `/content/experiments/{EXPERIMENT_NAME}/landslide_mt_{model}_{mode}_seed{N}/` |
| Drive persist | `/content/drive/{GDRIVE_SAVE_FOLDER}/{EXPERIMENT_NAME}/...` |

## Frozen SSL recipe
EMA 0.99, conf 0.8, Focal multiclass ignore_index=-1, AdamW 1e-4 wd 0.1, StepLR γ0.9 every 10 ep, weak vs HorizontalFlip strong, RGB 224, 10 epochs, train/=15% labeled subset.

## Matrix
- Required SSL: 6 models × seeds `[0,1,2]` = 18
- SupOnly: minimum Prithvi + strongest CV; prefer all six
- Primary metrics: test class-1 IoU + F1 (mean±std from `summary_mean_std.csv`)

## NOT in scope
Path B (6-band, SatMAE/TerraMind), 5% sampler, HTCR transforms, DDP, T4 paper rows.
