# Path A paper rewrite checklist (ICDSG 2026)

**Deadline:** EDAS submit by **5 Sep 2026**. Track 2 GeoAI, 4–6 pages IEEE.

**Source status:** `/Users/jason/Downloads/IEEE_Conference_Template.pdf` appears to be a blank IEEE template (no extractable Path A content; no `.tex`/`.docx` sibling found). Apply the checklist below in your actual draft source before converting to PDF.

## Must change

1. **Naming:** Mean Teacher / confidence-gated consistency SSL — **not** HTCR.
2. **Labels:** **15% only** — remove 5% arm language.
3. **Epochs:** **10**.
4. **Metrics:** class-1 **IoU + F1** primary; OA/pixel_acc secondary. **Discard any ~0.94 “mIoU”** that was pixel accuracy.
5. **Models:** Prithvi + UNet(R34) + DeepLabV3+(R50) + FCN(R50) + SegFormer(mit_b2) + TransUNet(R50-ViT-B/16); plus SupOnly controls.
6. **Claim:** Indonesia OOD geographic hold-out under a **shared** SSL recipe; GeoFM vs ImageNet CV; SSL vs SupOnly on the same labeled set.
7. **Drop:** multi-modal / six-band / “no domain mismatch”; “first Prithvi+SSL”; iso-FLOP / capacity-matched claims.
8. **Limitations:** RGB vs Prithvi HLS pretraining confound; non-iso-FLOP; T4 smoke ≠ A100 reported.
9. **§III data:** Align with `dataset_split_audit.json` from the notebook (or rewrite geography to what folders actually contain).
10. **Reporting:** numbers only from A100 `summary_mean_std.csv` / `benchmarks.csv` on Drive (`reportable=True`).

## Venue framing

ICDSG 2026 Track 2 — disaster / remote sensing GeoAI application paper, not a new-algorithm claim.
