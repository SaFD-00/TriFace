# Primary sources and attribution

Sources checked on 2026-11-30. TriFace implements the published equations with AI coding assistance. Dependency code remains in its own packages. Cite the method sources and describe the scope of AI assistance in the course report.

## Assignment
- Kyuhong Shim. **Final Project: Unconditional Face Generation** (2026-11-30). Course handout.
- The autoencoder linked on PDF page 5 is [diffusers/FLUX.1-vae](https://huggingface.co/diffusers/FLUX.1-vae).
- AE config/history: https://huggingface.co/diffusers/FLUX.1-vae/blob/main/config.json
  - Config: AutoencoderKL, 16 latent channels, four image encoder blocks.
  - Pinned observed upload revision: `c7628b9ba6c70ff093547d67f5ea12f52ed8ae10`.

## Model and optimizer design
[R1] Kingma & Welling. **Auto-Encoding Variational Bayes.** ICLR 2014.
https://arxiv.org/abs/1312.6114
- Reparameterization and diagonal-Gaussian KL. Applied in `src/models/vae.py`.

[R2] Higgins et al. **beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework.** ICLR 2017.
https://openreview.net/forum?id=Sy2fzU9gl
- Bibliographic background for beta weighting. The live OpenReview page required browser verification during research; the operational beta-VAE specification here is taken directly from the assignment, NOT an unverified paper hyperparameter. Our beta=0.05 is an engineering starting value, not a quoted optimum.

[R3] Nichol & Dhariwal. **Improved Denoising Diffusion Probabilistic Models.** ICML 2021.
https://proceedings.mlr.press/v139/nichol21a.html
https://proceedings.mlr.press/v139/nichol21a/nichol21a.pdf
https://github.com/openai/improved-diffusion
- Cosine alpha-bar schedule with s=0.008. We do not reproduce learned variance/hybrid likelihood training; we use epsilon MSE, optionally Min-SNR weighted.

[R4] Dhariwal & Nichol. **Diffusion Models Beat GANs on Image Synthesis.** NeurIPS 2021.
https://github.com/openai/guided-diffusion/blob/main/guided_diffusion/unet.py
- Consulted the authors' U-Net design for timestep scale/shift normalization and residual/attention patterns. This project implements a smaller unconditional level-wise U-Net and does NOT use classifier guidance.

[R5] Song, Meng & Ermon. **Denoising Diffusion Implicit Models.** ICLR 2021.
https://arxiv.org/abs/2010.02502
https://huggingface.co/docs/diffusers/api/schedulers/ddim
- Deterministic eta=0 sampling and reduced NFE. Our starting preset is 50 leading-spaced calls; latent clipping disabled.

[R6] Hang et al. **Efficient Diffusion Training via Min-SNR Weighting Strategy.** ICCV 2023.
https://arxiv.org/abs/2303.09556
https://github.com/TiankaiHang/Min-SNR-Diffusion-Training
- Epsilon loss weight min(SNR,gamma)/SNR; gamma=5 is a transferable starting recipe, not verified optimal for this assignment. Plain MSE ablation supplied.

[R7] Peebles & Xie. **Scalable Diffusion Models with Transformers.** ICCV 2023.
https://arxiv.org/abs/2212.09748
https://github.com/facebookresearch/DiT/blob/main/models.py
https://github.com/facebookresearch/DiT/blob/main/train.py
- Architecture source: adaLN-Zero, fixed 2D sinusoidal positions, Xavier linears, small-normal time MLP, zero gates/output.
- Training anchor: AdamW lr=1e-4, betas=(0.9,0.999), weight_decay=0, effective batch 256, EMA 0.9999.
- Their task is conditional ImageNet diffusion, not our unconditional FFHQ flow task. We remove labels/CFG, predict velocity and change model dimensions. Our 1000-update LR warmup and adaptive EMA warmup are engineering adaptations, not exact DiT replication.

[R8] Lipman et al. **Flow Matching for Generative Modeling.** ICLR 2023.
https://arxiv.org/abs/2210.02747
- Conditional vector-field regression and ODE generation. Follow handout's data-at-0/noise-at-1 convention exactly.

[R9] Esser et al. **Scaling Rectified Flow Transformers for High-Resolution Image Synthesis.** ICML 2024.
https://proceedings.mlr.press/v235/esser24a.html
https://arxiv.org/html/2403.03206v1
- Logit-normal time sampling: t=sigmoid(N(0,1)) initial recipe. No multimodal branches, text encoders, CFG, DPO or pretrained flow network are imported.

[R10] Lu et al. **DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models.**
https://arxiv.org/abs/2211.01095
https://huggingface.co/docs/diffusers/api/schedulers/multistep_dpm_solver
- TriFace uses the optional second-order multistep scheduler in diffusers with epsilon prediction and thresholding disabled. The CPU smoke check covers the 25- and 50-evaluation presets with synthetic inputs. [Validation record](docs/VALIDATION.md)

[R11] Parmar, Zhang & Zhu. **On Aliased Resizing and Surprising Subtleties in GAN Evaluation.** CVPR 2022 / clean-fid.
https://github.com/GaParmar/clean-fid
https://github.com/GaParmar/clean-fid/blob/main/cleanfid/fid.py
https://github.com/GaParmar/clean-fid/blob/main/cleanfid/features.py
- Final self-reported FID uses standard Inception-v3 in clean mode on FFHQ 60000–69999 and the exact submission PNGs.

[R12] Ichikawa & Hukushima. **Learning Dynamics in Linear VAE: Posterior Collapse Threshold, Superfluous Latent Space Pitfalls, and Speedup with KL Annealing.** AISTATS 2024.
https://proceedings.mlr.press/v238/ichikawa24a.html
- Motivation to monitor KL and posterior behavior instead of blindly maximizing beta. Results are for a linear theoretical setting and do not determine the optimal FFHQ beta.

[R13] Sabour, Fidler & Kreis. **Align Your Steps: Optimizing Sampling Schedules in Diffusion Models.** ICML 2024.
https://proceedings.mlr.press/v235/sabour24a.html
- Motivation for comparing time-grid choices at fixed NFE. TriFace's log-SNR and quadratic grids are development hypotheses.

[R14] Karras, Laine & Aila. **A Style-Based Generator Architecture for Generative Adversarial Networks (StyleGAN).** CVPR 2019.
https://arxiv.org/abs/1812.04948
- Motivation for mapping a low-dimensional 1D Gaussian vector z through a style MLP into learned constant canvas modulation (AdaGN) inside the `global_style` Latent VAE decoder (`src/models/vae.py`). No adversarial discriminator, perceptual loss, or truncation trick is used.

[R15] Karras et al. **Elucidating the Design Space of Diffusion-Based Generative Models (EDM)** (NeurIPS 2022, https://arxiv.org/abs/2206.00364) and **Analyzing and Improving the Training Dynamics of Diffusion Models (EDM2)** (CVPR 2024, https://arxiv.org/abs/2312.02696).
- Motivation for 1/sqrt(2) U-Net skip scaling, residual avgpool/upsample transitions, and cosine LR/EMA tuning in `edm_unet` (`src/models/diffusion.py`). TriFace stays strictly on discrete-time pure epsilon prediction without external preconditioning wrappers.

[R16] Hoogeboom, Heek & Salimans. **simple diffusion: End-to-end diffusion for high resolution images.** ICML 2023.
https://arxiv.org/abs/2301.11093
- Motivation for shifting log-SNR (`shifted_cosine`, `logsnr_shift=-0.5`) on high-dimensional 16×16×16 FLUX latents.

[R17] Su et al. **RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE).** Neurocomputing 2024 / arXiv:2104.09864.
- Used for 2D axial Rotary Position Embeddings on the 16×16 token grid in `lightning_dit` (`src/models/common.py`, `src/models/flow.py`).

[R18] Bao et al. **All are Worth Words: A ViT Backbone for Diffusion Models (U-ViT).** CVPR 2023.
https://arxiv.org/abs/2209.12152
- Motivation for long U-Net-style skip connections between symmetric encoder and decoder Transformer blocks in `lightning_dit` (`use_long_skip=true`).

[R19] Yao, Yang & Wang. **Reconstruction vs. Generation: Taming Optimization Dilemma in Latent Diffusion Models (LightningDiT).** CVPR 2025.
https://arxiv.org/abs/2501.01423
- Architectural recipe combining RMSNorm, QK-Norm, SwiGLU, 2D RoPE, and adaLN-Zero in `lightning_dit` (`src/models/flow.py`). Trained purely from random initialization on FFHQ-128 without external VA-VAE distillation or CFG.

[R20] Dehghani et al. **Scaling Vision Transformers to 22 Billion Parameters (QK-Norm).** ICML 2023 (https://arxiv.org/abs/2302.05442); Shazeer. **GLU Variants Improve Transformer (SwiGLU).** arXiv:2002.05202.
- Stabilizing attention logits and improving FFN expressivity in `edm_unet`, `global_style` VAE, and `lightning_dit`.

[R21] Hairer, Nørsett & Wanner. **Solving Ordinary Differential Equations I: Nonstiff Problems.** Springer.
- Classical variable-step Adams-Bashforth multistep ODE integration (`ab2`, `ab3`) used for 50-NFE rectified-flow integration (`src/sampling.py`).

## TriFace implementation choices
Widths, VAE geometry and beta, update budgets, 1,000-step learning-rate warmup, EMA warmup, cache design, and the internal-validation split are TriFace design choices. [Research notes](docs/RESEARCH_NOTES.md) distinguish the baseline settings from the selected submission presets. The submitted report gives the measured FID and its evaluation conditions.
