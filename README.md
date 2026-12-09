# Silhouette-Based Anomaly Detection for CNC Cutting Tools (`ELTE-TCM-46k`)

Research workspace implementing [ali_sil_v0_en_AM.pdf](docs/ali_sil_v0_en_AM.pdf) and multi-track publishable anomaly detection methods for 115 CNC cutting tools (`tool001`–`tool115`, 43,712 tilt-corrected binary masks).

## Experimental Protocol (`splits/outer_5fold_v1.json` + `src/eval/protocol.py`)
- **Zero-leakage tool-level 5-fold outer CV** across 105 primary tools (39 normal `new`+`used`, 66 `fractured`).
- **Supplementary classes (`worn`: 6, `deposit`: 4)** are strictly excluded from all training/validation splits and evaluated separately.
- **Dual reporting:** All-Primary (105 tools) AND Geometry-Matched (96 tools: `endmill`, `drill`, `taper`), since `chamfer`, `central_drill`, `reamer`, and `t_slot` contain zero normal tools.
- **Three Decision Variants (frozen shared model):**
  - **V1**: Normal-only quantile threshold (`P95` / `P99`) fit on `val_normal`.
  - **V2**: Single threshold maximizing Macro-F1 on labeled validation tools (`val_normal` + `val_fractured`).
  - **V3**: Balanced L2-regularized Logistic Regression meta-model tuned via inner stratified CV on `val_labeled`.

## Method Tracks
- **Baseline 0**: DSI baselines (CSV & refined-mask recomputed DSI).
- **Track A (`track_a_ae`)**: Silhouette ConvAE & Masked/Denoising AE (BCE+Dice and Boundary/Tip-Weighted loss, `256×256` & `512×512`).
- **Track B (`track_b_cross_angle`)**: Cross-Angle Periodic/Multi-View Silhouette Reconstruction AE (`[-15°, +15°, +180°] -> θ`).
- **Track C (`track_c_sino_ae` + `run_local_baselines.py`)**: 2D Rotational Sinogram Cross-Angle Periodicity + Circular-Padded Masked-Wedge Inpainting ConvAE.
- **Track D (`track_d_patchcore`)**: Frozen Pretrained Vision Backbone (ResNet50 / ConvNeXt / DINOv2) + kNN Memory Bank on 3-channel Geometric Distance-Transform Maps.

## Smooth Local ↔ Colab Workflow
1. Local preprocessing & QA:
   - `python3 src/preprocess/audit_and_extract.py`
   - `python3 src/preprocess/pack_for_colab.py`
   - `python3 src/models/run_local_baselines.py`
2. Sync compact packs to private HF dataset (`alirezafalah/ELTE-TCM-46k-sil-crops`) and code/splits to GitHub.
3. Run `notebooks/colab_experiment_loop.ipynb` on Colab GPU (auto-pulls latest code & auto-pushes `results/*.json`).
4. Summarize & diagnose failure cases locally: `python3 src/eval/summarize_results.py`.
