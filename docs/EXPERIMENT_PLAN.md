# TriFace controlled experiment plan

Choose settings using the held-out subset of the training IDs. Store development results under `artifacts/dev/`.

| Order | Family | Single factor | Initial candidates |
|---|---|---|---|
| 1 | VAE | beta | 0.02, 0.05, 0.10 |
| 2 | VAE | Gaussian bottleneck | 16x4x4 vs 32x4x4, same beta reduction |
| 3 | Diffusion | epsilon loss weight | plain MSE vs Min-SNR gamma5 |
| 4 | Diffusion | dropout (if overfit) | 0 vs 0.1 |
| 5 | Flow | training time distribution | uniform vs logit-normal(0,1) |
| 6 | Diffusion | solver with fixed weights | DDIM50 vs DPM++2M50; also 25-NFE cost point |
| 7 | Flow | solver with fixed weights | Euler50 vs full Heun25 (50 NFE), Euler24 vs full Heun12 (24 NFE) |

For training comparisons, use the same seed, effective batch, fitting and validation IDs, optimizer updates, warmup length, and normalization. For sampler comparisons, reuse the exact checkpoint and per-image initial-noise seeds. Measure time per image to compare runtime across architectures at a shared NFE budget.

Record `run, model, one_changed_factor, checkpoint, parameters, updates, effective_batch, train_seconds, GPU_peak_bytes, sampler, actual_NFE, dev_FID_count, dev_FID, notes`. Keep failed runs and settings in the experiment log; do not erase failures to make results appear better.

The core suite sets 20,000 updates with EMA snapshots every 5,000 updates. Seal a plan against a measured budget before running it. Inspect multiple checkpoints and fit and held-out objective trends. Use a second seed for close candidates when compute permits.

## Improvement suites

Each suite under `configs/experiments/` varies one factor against a control that matches the submission recipe at the 20,000-update development horizon.

| Suite | Control | Candidates |
|---|---|---|
| `tri_vae.yaml` | beta 0.50, 32x8x8 bottleneck | beta 0.35, 0.20 |
| `tri_diffusion.yaml` | attention at 8, 4 | attention at 16, 8, 4 |
| `tri_flow.yaml` | logit mean 0 | logit mean -0.5, +0.5 |

Every trial is scored with two generation seeds. Among candidates whose paired FID differences from the control are both negative, the one with the lowest mean difference is adopted. Otherwise the control setting is kept. Each condition is trained once, so the comparison does not measure variation across training seeds. The scores use 2,000 development images and do not predict a final FID.

Training plans are sealed with `configs/experiments/tri_*.yaml`. `scripts/experiment.py queue` runs them in order on one free GPU at a time.

## Budget and reports

The benchmark times four 50-update windows after 50 successful warmup updates. If the difference between the fastest and slowest windows exceeds 10% of the median rate, start a fresh pilot and time 500 successful updates. The budget uses the slowest measured window, reserves 20% of available GPU time, subtracts measured overhead, then assigns 25% of the remaining training time to development.

Comparison reports use matched update counts by default. A wall-clock suite declares `comparison: wall_clock` and `target_training_seconds` before sealing. Runs qualify for that group within 10% of the target. Solver groups match the checkpoint, sampler NFE, reference, and seeds. Diagnostic rows record the actual EMA profile and common held-out inputs.

For the final recipes, use each model's full-60k preset and carry over the selected architecture, objective and solver settings. Record the selected development receipt and checkpoint digest alongside the new training seed, measured update budget and resolved final configuration. Use a separate full-60k cache and train from random initialization. Validate each resolved YAML with `load_config(path, stage="final_preflight")` and audit its parameter and NFE counts with `scripts/audit_config.py`.

Evaluate exactly 10,000 generated PNGs per model with standard Inception-v3 in clean-fid clean mode against the verified FFHQ test statistics for IDs 60000–69999. Package the exact evaluated image sets and their receipts from the selected release. [Submission workflow](../submissions/README.md)

## Final architecture, schedule, and 50-NFE solver selection

The canonical submission presets (`configs/submission/{vae,diffusion,flow}.yaml`) were selected through controlled 58k/2k development comparisons recorded in `docs/validation/development_comparisons.json` (seed `514159`, 2,000 generated images, clean-fid):
- **VAE (15k updates, 1 NFE)**: `global_style` 1D `z=64, β=0.01` (`45.50M`) achieved dev FID `142.16` (vs `z=64, β=0.02`: `144.34`; `β=0.005`: `147.39`; `z=80, β=0.01`: `151.11`; decoder dropout `0.05`: `189.80`).
- **Flow (20k updates + 50-NFE ODE sweep)**: `LightningDiT` `patch=1, dim=480, depth=11` with U-ViT long skips and `logit_mean=-0.5` (`48.85M`) achieved `36.39` under Heun-25 (`no-skip`: `39.10`, `mu=0.0`: `39.56`), and `ab2` 50 steps `quadratic_noise` improved it further to `35.24`.
- **Diffusion (20k updates + 50-NFE sweep)**: `edm_unet` `blocks=3 [176, 320, 416]` (`77.56M`) with `shifted_cosine (logsnr_shift=-0.5)`, unweighted ε-MSE, `lr=4e-4`, `dropout=0.05` achieved `54.63` under `dpmpp2m` 50 steps `linspace` (`dpmpp2m` beat `ddim power_ddim_085` by 3.84 FID and `ddim leading` by 6.96 FID; `p2` and `soft_min_snr` degraded FID by 11–15 points).

## Earlier exploratory baseline trials (historical record)

Earlier first-round single-factor suites (`configs/experiments/tri_*.yaml`, historical presets archived in `configs/experiments/historical/`) tested incremental adjustments on top of the initial `spatial8` baseline (32×8×8 VAE, 64.11M U-Net, `patch=2` DiT). The `tri_*.yaml` suites used 58,000 fitting images and a 2,000-image internal reference drawn from the first 60,000 FFHQ IDs. Each row used 20,000 updates with training seed 20261213. Each FID column used 2,000 generated images. We selected the lowest mean within a family among candidates that improved on its control for both generation seeds. Means and differences use unrounded FID values.

| Trial | Factor | Value | 514159 | 614159 | Mean | Mean change | Selection |
|---|---|---|---:|---:|---:|---:|---|
| V00 | `vae.beta` | 0.5 | 208.65 | 210.03 | 209.34 | +0.00 | control |
| V01 | `vae.beta` | 0.35 | 204.94 | 204.83 | 204.88 | -4.46 | selected |
| V02 | `vae.beta` | 0.2 | 234.13 | 236.24 | 235.19 | +25.84 | rejected |
| F00 | `flow.logit_mean` | 0.0 | 121.43 | 121.68 | 121.56 | +0.00 | control |
| F01 | `flow.logit_mean` | -0.5 | 109.06 | 109.46 | 109.26 | -12.29 | selected |
| F02 | `flow.logit_mean` | 0.5 | 133.47 | 132.67 | 133.07 | +11.52 | rejected |
| D00 | `model.attention_resolutions` | [8, 4] | 87.30 | 86.46 | 86.88 | +0.00 | control |
| D01 | `model.attention_resolutions` | [16, 8, 4] | 82.94 | 82.17 | 82.56 | -4.33 | selected |

F01 resumed from its saved optimizer and RNG state at update 3,000 after a host interruption. Its training logs lack entries between updates 2,100 and 3,100. Both evaluation receipts verified. The single training seed leaves sensitivity to initialization unmeasured. These development scores cannot establish final FID on the separate 10,000-image reference.

## Time grid comparisons at 50 evaluations

Each family reused one selected EMA checkpoint and two fresh generation seeds. Full Heun used 25 steps and DDIM used 50 steps. All 12 evaluations used 2,000 images and 50 network calls per image. A new grid had to improve FID on both seeds to replace the control.

| Trial | Parent | Spacing | 714159 | 814159 | Mean | Mean change | Selection |
|---|---|---|---:|---:|---:|---:|---|
| SF00 | F01 | `quadratic_noise` | 109.74 | 109.23 | 109.48 | +0.00 | selected |
| SF01 | F01 | `power_heun_150` | 110.01 | 109.43 | 109.72 | +0.24 | rejected |
| SF02 | F01 | `power_heun_250` | 109.86 | 109.38 | 109.62 | +0.14 | rejected |
| SD00 | D01 | `leading` | 81.18 | 80.75 | 80.97 | +0.00 | control |
| SD01 | D01 | `power_ddim_085` | 77.90 | 77.62 | 77.76 | -3.20 | selected |
| SD02 | D01 | `power_ddim_115` | 83.16 | 82.56 | 82.86 | +1.89 | rejected |
