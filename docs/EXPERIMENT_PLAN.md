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

The benchmark times four 50-update windows after 50 successful warmup updates. If the difference between the fastest and slowest windows exceeds 10% of the median rate, start a fresh pilot and time 500 successful updates. The budget uses the slowest measured window, reserves 20% of available GPU time, subtracts measured overhead, then assigns 25% of the remaining training time to development.

Comparison reports use matched update counts by default. A wall-clock suite declares `comparison: wall_clock` and `target_training_seconds` before sealing. Runs qualify for that group within 10% of the target. Solver groups match the checkpoint, sampler NFE, reference, and seeds. Diagnostic rows record the actual EMA profile and common held-out inputs.

For the final recipes, use each model's full-60k preset and carry over the selected architecture, objective and solver settings. Record the selected development receipt and checkpoint digest alongside the new training seed, measured update budget and resolved final configuration. Use a separate full-60k cache and train from random initialization. Validate each resolved YAML with `load_config(path, stage="final_preflight")` and audit its parameter and NFE counts with `scripts/audit_config.py`.

Evaluate exactly 10,000 generated PNGs per model with standard Inception-v3 in clean-fid clean mode against the verified FFHQ test statistics for IDs 60000–69999. Package the exact evaluated image sets and their receipts from the selected release. [Submission workflow](../submissions/README.md)
