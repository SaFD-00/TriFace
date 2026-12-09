# TriFace implementation overview

TriFace implements the course final project *Unconditional Face Generation*, dated 2026-11-30. The local handout `.claude/references/project_final.pdf` governs the data split, model constraints, evaluation, and delivery format.

## Training and evaluation

- Training normalizes each batch using fitted channel statistics and stores those statistics in checkpoints.
- The frozen autoencoder comes from the course-linked `diffusers/FLUX.1-vae` repository.
- Final FID uses standard Inception-v3 in clean-fid's clean mode. The reference mean and covariance come from FFHQ thumbnails 60000–69999 and are reused for all three submitted image sets.
- Nearest-neighbor diagnostics re-encode generated 8-bit RGB images and search normalized FLUX latents of fitting images by squared L2 distance.
- Scripts support direct execution and Python module entry points.
- Training supports BF16, FP16, and FP32. If an FP16 optimizer step overflows, training skips the EMA update and leaves the update count at its current value.
- Sampling validates the evaluation budget before generation and counts actual model calls.
- The sampling manifest records settings, seeds and hashes for the images and checkpoint. Generation can replay its settings after checking the checkpoint hash. Final validation checks completeness and verifies image hashes against the manifest.

## Model defaults

- The VAE uses a residual network with a spatial Gaussian posterior and an explicit beta-weighted loss reduction. The baseline has a 32×4×4 posterior and beta 0.05. The submission preset uses 32×8×8 and beta 0.5.
- The diffusion U-Net uses scale/shift timestep conditioning, zero-initialized residual and output layers, and optional Min-SNR epsilon weighting.
- The diffusion submission preset uses plain epsilon MSE and DDIM with 50 leading steps.
- The flow Transformer uses independently initialized blocks, adaLN-Zero, fixed 2D positions, Xavier and small-normal initialization, `1000*t` time embeddings, and a logit-normal time distribution. The submission preset trains for 400,000 updates and uses full Heun on a quadratic-noise grid with 25 steps and 50 evaluations.
- The VAE, diffusion U-Net, and flow Transformer have 46,901,840, 64,110,416, and 48,248,384 parameters, respectively.
- The optimizer, EMA, and batch defaults draw on DiT. `RESEARCH_NOTES.md` explains the choices for TriFace.

## Workflow

- Data loading searches subdirectories and validates numeric image IDs.
- The cache stores memory-mapped latents. Horizontal augmentation flips RGB inputs before encoding.
- The development split comes from the training set. Development and final runs fit separate normalization statistics. Development checkpoints, logs, samples, and metrics are stored in `artifacts/dev/`.
- Training checkpoints save the optimizer, scaler, EMA, data RNG and the CPU and selected GPU RNG states. Resuming from `last.pt` preserves run identity, reconciles logs to the saved update, and records each segment's environment and parent checkpoint hash. A synthetic test checks exact state equality with uninterrupted training.
- Final outputs in `submissions/` feed the iCampus package (code, report, and separate qualitative PNGs) and the Google Drive archives (selected checkpoints and the exact PNGs used to compute FID).
