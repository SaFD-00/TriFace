# TriFace 연구 기반 초기 설정과 구현 결정

이 파일은 `.claude/references/project_final.pdf`의 필수 조건을 바탕으로 TriFace에 적용한 방법과 초기 하이퍼파라미터의 근거를 설명한다. 문헌의 결과는 논문 자체의 실험 조건에 해당한다. 각 [R번호]의 원문 링크는 루트 `REFERENCES.md`에 있다.

## 1. 최종 제출 preset과 기본 preset

최종 제출에 사용하는 정본 설정은 `configs/submission/{vae,diffusion,flow}.yaml`이다. 아래 표는 `configs/{vae,diffusion,flow}.yaml`의 초기 기본 출발점이며, 개발 비교를 거쳐 채택한 최종 제출 아키텍처·스케줄·50-NFE 솔버는 [9절](#9-최종-제출-아키텍처스케줄50-nfe-솔버-configssubmissionyaml)에 정리한다. 초기 탐색에서 시도했던 `spatial8`(32×8×8 공간 VAE, 64.11M U-Net, `patch=2` DiT) 및 `tri_*` 설정은 `configs/experiments/historical/`에 기록용으로 남아 있다. 모든 preset의 파라미터 수와 실제 NFE는 아래 상한 안에 있다.

| 설정 | Latent VAE | Latent Diffusion | Latent Flow Matching |
|---|---|---|---|
| 구조 | 공간 latent를 갖는 residual encoder/decoder | timestep scale/shift residual U-Net | time-only DiT-style Transformer |
| 채널/폭 | 160 -> 320 -> 640 | 160 -> 320 -> 480 | hidden 512, 10 blocks |
| 공간 크기 | 16 -> 8 -> 4 | 16 -> 8 -> 4 | 16x16, patch 2x2 -> 64 tokens |
| 내부 Gaussian z | 32x4x4 = 512 dimensions | 시작 noise 16x16x16 | 시작 noise 16x16x16 |
| 실제 파라미터 | 46,901,840 | 64,110,416 | 48,248,384 |
| 제한 | 50M, encoder+decoder 합산 | 80M | 50M |
| AdamW LR | 2e-4 | 1e-4 | 1e-4 |
| Adam betas | (0.9,0.999) | (0.9,0.999) | (0.9,0.999) |
| weight decay | 0 | 0 | 0 |
| effective batch | 128 | 256 | 256 |
| micro / accumulation | 32 / 4 | 32 / 8 | 32 / 8 |
| LR warmup | 1,000 updates | 1,000 updates | 1,000 updates |
| 이후 LR | cosine, 마지막 initial LR의 0.1 | constant | constant |
| 기본 update horizon | 100,000 | 200,000 | 200,000 |
| EMA decay 상한 | 0.999 | 0.9999 | 0.9999 |
| 생성 | decoder 한 번 | DDIM 50 | full Heun 25 steps |
| 실제 NFE | 1 | 50 | 50 |

수치는 `scripts/audit_config.py`로 다시 계산할 수 있다. 학습 횟수는 **microbatch 횟수가 아니라 optimizer update 횟수**다. 위 학습 횟수는 검증된 최적점도 최소 요구조건도 아니다. GPU·과적합·개발 세트 결과에 따라 사전에 정할 학습 예산이다. 더 큰 모델/더 긴 학습이 항상 좋은 FID를 보장하지 않는다.

## 2. 공유 FLUX latent

과제 PDF 5페이지의 실제 링크는 `diffusers/FLUX.1-vae`다. 통합 T2I 파이프라인이 아니라 이 AutoencoderKL만 로드한다. `posterior.mode()`로 얻은 raw h를 저장하고, 학습 fitting ID들의 h로 채널 평균·표준편차를 계산한다.

`x=(h-mu)/std -> generator 학습 -> x_hat -> h_hat=x_hat*std+mu -> AE.decode(h_hat)`

생성 모델은 모두 **정규화된 x**를 학습한다. 배치 로더에서 각 latent에 채널별 정규화를 적용하고, 생성 시 공유 AE로 디코딩하기 전에 같은 통계로 역정규화한다. 회귀 테스트는 학습 배치에 정규화가 적용되는지 확인한다.

FLUX pipeline용 scaling_factor/shift_factor를 중복 적용하지 않는다. 여기서는 raw encode/decode 좌표계를 양쪽에서 일관되게 사용한다. `0.18215` 같은 다른 AE의 상수를 복사하지 않는다. `mode` 선택은 과제가 직접 지정한 항목이 아니라 결정적 캐시를 위한 선택이다.

수평 뒤집기는 원본 RGB에 적용한 다음 AE로 다시 인코딩한다. `flip(E(image)) == E(flip(image))`라고 가정하지 않는다. 통계는 원본 fitting ID만으로 구하며, 뒤집은 이미지는 augmentation으로만 사용한다.

## 3. VAE: 작은 reconstruction loss만으로 모델을 선택하지 않는다

[R1]의 reparameterization과 Gaussian KL, 과제의 beta-VAE 목적함수를 그대로 사용한다. 얼굴의 배치 정보를 보존할 수 있다는 **구현 가설**에 따라 bottleneck에 4x4 공간 구조를 남긴다.

### beta의 단위

코드의 손실은 다음과 같다.

`L = (sum_over_4096((x-x_hat)^2) + beta * sum_over_z_dims(KL)) / 4096`

그리고 배치 평균을 취한다. 양쪽을 동일한 4096으로 나누므로 과제 수식의 beta 비율은 유지된다. `MSE.mean + beta * KL.mean`와 동일한 beta를 갖는다고 생각하면 안 된다. z 크기를 바꾸어도 reconstruction과 KL을 각자 다른 방식으로 mean하지 않는다.

기본 beta는 0.05이며 20,000 updates에 걸쳐 0에서 선형으로 증가한다. 제출 preset은 같은 warmup 길이로 beta 0.5에 도달한다. 작은 beta는 reconstruction에 유리해도 표준정규 prior에서 생성할 때 실패할 수 있고, 큰 beta는 입력 정보를 충분히 전달하지 못할 수 있다. [R12]는 KL annealing과 posterior collapse 위험의 연구 근거다. TriFace의 β는 과제 실험에서 비교한 설정이다.

개발용 VAE의 검증 손실과 `best_validation_objective.pt` 선정에는 설정의 최종 beta를 사용한다. 모든 체크포인트가 같은 손실 기준에서 비교된다. Warmup은 학습 update에 적용한다.

초기화는 Conv의 PyTorch 기본 초기화, posterior head N(0,0.01^2), bias=0이다. log-variance는 FP32에서 [-12,8]로 제한해 exp 수치 폭주를 막는다. z 입력에서 decoder가 한 번에 16x16x16을 생성한다. 이미지에서 decoder로 직접 이어지는 skip은 없다. Perceptual/adversarial loss는 추가하지 않는다.

TensorBoard의 reconstruction_mse, kl_sum, posterior_mu_rms, posterior_std_mean을 함께 본다. 이 통계는 진단 지표이며, 그 자체로 FID나 memorization을 증명하지 않는다.

## 4. Diffusion: residual U-Net + cosine + Min-SNR

[R3]의 cosine schedule(s=0.008), [R4]의 시간 scale/shift conditioning, [R5]의 DDIM을 사용한다. 해상도 8과 4에서 multi-head self-attention을 수행한다. GroupNorm/SiLU를 사용하므로 BatchNorm running statistics에 의존하지 않는다. Residual 마지막 convolution, attention 출력 projection, U-Net 최종 출력은 zero-initialize한다.

학습 target은 epsilon이다. 기본 preset은 Min-SNR gamma=5 [R6]를 적용하고 제출 preset은 plain epsilon MSE를 사용한다.

`SNR=alpha_bar/(1-alpha_bar)`
`weight=min(SNR,5)/SNR`
`loss=mean(weight * per_example_epsilon_MSE)`

과제는 diffusion loss 변경을 허용한다. 비교 결과는 TriFace의 dev split, checkpoint 및 sampler 조건에서 해석한다. [R6]의 학습 가속률은 논문이 평가한 데이터셋과 설정에 해당한다.

### 50-call DDIM 초기 설정

eta=0, leading spacing으로 `t=980,960,...,0`을 사용한다. 학습은 여전히 0..999의 모든 timestep을 샘플링한다. cosine 마지막 timestep의 alpha_bar는 극히 작으므로 epsilon 오차를 x0로 환산할 때 크게 증폭할 수 있다. 여기서는 표준 DDIM leading discretization을 보수적인 출발점으로 택했다.

이는 정확히 t=999의 training terminal distribution에서 시작하는 것과 같지는 않다. 초기 Gaussian과 t=980의 분포 사이의 근사 차이가 있으며, linspace(999,...,0)보다 항상 좋다고 주장하지 않는다. spacing은 결과 메타데이터에 기록한다.

같은 50 NFE 안에서 호출 시점만 옮기는 비교용 격자도 있다. DDIM의 `power_ddim_085`와 `power_ddim_115`는 `round(980*(1-i/49)^ρ)`에서 ρ=0.85와 1.15를 쓴다. Heun의 `power_heun_150`과 `power_heun_250`은 `1-(i/25)^p`에서 p=1.5와 2.5를 쓰며, `quadratic_noise`는 p=2에 해당한다. ρ와 p는 이 과제에서 정한 탐색 값이며 문헌의 최적값이 아니다.

정규화 latent는 픽셀과 달리 [-1,1] 범위가 아니므로 x0 clipping, dynamic thresholding을 사용하지 않는다. 51 steps를 요청하면 50으로 몰래 줄이지 않고 오류를 발생시킨다.

DPM-Solver++ 2M의 25/50 NFE preset [R10]은 **선택적 비교 후보**다. epsilon 예측 모델과 diffusers의 `linspace` sampler를 사용한다. 한 단계에서 모델을 한 번 호출하고 이전 step의 예측값을 함께 사용한다. 합성 입력으로 25회와 50회 호출을 확인했다. [검증 기록](VALIDATION.md)

설정 감사와 추론은 모델을 호출하기 전에 scheduler grid를 검사한다. DDIM steps는 학습 timestep 수 이하여야 하며, DPM++의 timestep과 sigma는 단계마다 엄격히 감소해야 한다.

## 5. Flow: DiT 초기화와 RF 시간 샘플링을 분리해서 적용

[R7]의 Transformer 구조·초기화와 [R8,R9]의 flow 목적함수를 결합한다. 이것은 원본 DiT 또는 Stable Diffusion 3 전체 모델의 재현이 아니다.

- 2x2 latent patch, 64 tokens, width512/depth10/heads8/MLP ratio4.
- 학습 가능한 class/text embeddings는 없다. 시간만 조건으로 주입한다.
- 2D sine/cosine 위치 정보는 고정 buffer다.
- Linear 및 patch projection: Xavier uniform.
- Time MLP: N(0,0.02^2); sinusoidal features의 입력은 1000*t.
- 각 block의 scale/shift/gate projection, 최종 modulation/output: zero initialization.
- block들은 서로 독립적으로 초기화한다. 같은 encoder layer를 복제한 뒤 같은 초기 가중치가 남는 문제를 피한다.

[R9]에서 중간 시간대를 더 자주 학습하는 logit-normal 전략을 가져와 `t=sigmoid(N(0,1))`을 기본값으로 둔다. 순수 uniform 분포도 ablation으로 제공한다. 이 시간 샘플링을 가져왔다고 원 논문의 T2I 성능을 기대할 수 있는 것은 아니다.

부호는 반드시 과제의 좌표계를 따른다.

`x_t=(1-t)*x0+t*epsilon`, `target=epsilon-x0`, `t:1->0`.

Heun의 dt는 음수이며, 마지막 t=0에서의 두 번째 평가까지 포함한다. Dev solver suite는 Heun 25와 Euler 50을 50 NFE에서, Heun 12와 Euler 24를 24 NFE에서 비교한다. 각 쌍은 같은 checkpoint와 시드를 사용하고 실제 호출 수를 기록한다. 제출용 Heun grid는 `t_i = 1 - (i/25)²`로 noise 쪽에 더 많은 점을 둔다.

## 6. Optimizer, EMA, precision

DiT 공식 학습 코드는 AdamW lr1e-4, betas(0.9,0.999), weight_decay0, effective batch256, EMA0.9999를 사용한다 [R7]. Diffusion/Flow의 출발점은 여기에 맞췄다. VAE의 lr2e-4와 batch128은 별도의 구현 선택이다.

원 DiT는 LR warmup 없이 학습했다. 이 코드의 1,000-update warmup은 작은 과제 환경의 보수적 변경이다. EMA도 처음부터 무조건 0.9999로 고정하지 않고 `min(target_decay,(1+update)/(10+update))`로 완화한다. 이 EMA warmup은 본 구현의 heuristic이다. 이를 원 DiT의 실험 설정이라고 인용하지 않는다.

Microbatch32가 메모리에 맞지 않으면 microbatch16/accumulation16으로 바꾸어 diffusion/flow effective batch256을 유지한다. 단일 GPU 기준이다. BF16을 우선 사용하고 지원되지 않으면 FP16+GradScaler를 사용한다. Loss, 통계, ODE 누적 상태, AE decode는 FP32이다. 실제 VRAM/속도는 측정해야 한다.

## 7. 상대평가를 위한 실험 순서

우선 과제 training 60k 내부에서 2k를 고정으로 떼어 development reference로 둔다. Dev fitting58k로만 정규화 통계를 구한다. official reference60000..69999는 튜닝에 사용하지 않는다. `dev_*.yaml`과 `make_dev_reference.py`가 이 절차를 지원한다.

첫 비교는 VAE beta, diffusion plain MSE vs gamma5, flow uniform vs logit-normal 정도로 제한한다. 이후 solver를 비교한다. 같은 초기 seed와 image count로 평가하고 한 번에 하나의 변수를 바꾼다. Dev FID2k는 유한 표본 편향이 있고 final FID10k와 직접 비교할 수 없다. 학습 loss가 가장 작은 checkpoint가 best FID라는 보장은 없다.

설정을 선택한 후 별도 full60k cache/statistics를 만들고 최종 모델을 새로 학습한다. 최종 평가 10k는 고정 seed로 한 번 생성해 hash와 함께 보존한다. 표준정규 noise의 temperature를 낮추거나 예쁜 이미지를 다시 뽑는 방식을 성능 개선으로 사용하지 않는다.

## 8. 검증 범위

CPU에서 기본 모델의 parameter cap/forward/backward/update, 수식의 reduction, 정규화 역변환, DDIM oracle, Flow ODE 방향, NFE, independent initialization, RNG-resume 동등성, 이미지 hash 검사를 실행했다. 정확한 결과는 `docs/VALIDATION.md`에 기록한다.

실제 FFHQ 학습, FLUX 실행, CUDA mixed precision, TensorBoard 기록과 clean-fid 검증 범위는 `docs/VALIDATION.md`에서 확인한다. TriFace의 최종 FID는 전체 학습 후 지정 FFHQ 테스트 통계와 정확한 제출 PNG로 계산한다.

## 9. 최종 제출 아키텍처·스케줄·50-NFE 솔버 (`configs/submission/*.yaml`)

과제 제약(무조건부 표준정규 입력, 동결 `diffusers/FLUX.1-vae`, 50M/80M/50M 파라미터 상한, 1/50/50 NFE 상한, pure $\beta$-VAE / pure $\epsilon$-pred / straight-path flow)을 100% 유지하면서 내부 58k/2k 개발 비교를 거쳐 채택한 최종 제출 설정은 다음과 같다.

| 모델 | 최종 제출 프리셋 | 핵심 연구 기반 설계 | 파라미터 수 | 추론 솔버 (NFE) |
|---|---|---|---|---|
| Latent VAE | `configs/submission/vae.yaml` | `global_style` [R14,R20]: 비대칭 인코더(`128/192/256`) → 1D 전역 Gaussian `z_dim=64`, 4-layer StyleMappingMLP + AdaGN 4×4→16×16 QK-Norm 디코더(`480/352/224`), `β=0.01`, `kl_warmup=10k` | 45,495,688 (≤50M) | 1-pass decoder (1) |
| Latent Diffusion | `configs/submission/diffusion.yaml` | `edm_unet` [R4,R15,R16,R20]: `blocks=3` (`176/320/416`), QK-Norm attention(`16,8,4`), ResBlock up/down, 1/√2 skip scaling, `dropout=0.05`, `shifted_cosine (logsnr_shift=-0.5)`, plain unweighted $\epsilon$-MSE | 77,555,252 (≤80M) | `dpmpp2m` 50 `linspace` [R10] (50) |
| Latent Flow | `configs/submission/flow.yaml` | `lightning_dit` [R7,R8,R9,R17,R18,R19]: `patch_size=1` (256 tokens), `dim=480, depth=11`, 2D RoPE, QK-Norm, SwiGLU, RMSNorm, U-ViT long skip, `logit_mean=-0.5` | 48,845,016 (≤50M) | `ab2` 50 `quadratic_noise` [R21] (50) |

개발 비교 결과(`docs/validation/development_comparisons.json`)에서 확인된 핵심 사실:
1. **VAE**: 초기 시도인 32×8×8 공간 latent의 사전분포 불일치(prior hole) 대신 1D 전역 `z_dim=64, β=0.01`을 사용해 복원 분산과 생성 분산을 정합시켰으며, 디코더 dropout은 출력 분산을 축소시켜 FID를 크게 악화시키므로 사용하지 않는다.
2. **Flow**: `patch=1`(256 tokens) + `LightningDiT` + U-ViT long skip 조합이 20k dev-2k FID를 `36.39`까지 낮췄고(초기 `patch=2` DiT 20k dev `121.56` 대비 대폭 개선), 50-step 가변 스텝 2차 Adams-Bashforth (`ab2`, `quadratic_noise`)가 25-step Heun 대비 1.15 FID를 추가 개선(`35.24`)했다.
3. **Diffusion**: 16채널 FLUX 잠재에서는 고-SNR 가중을 줄이는 `p2`/`soft_min_snr`보다 plain unweighted $\epsilon$-MSE가 일관되게 우수했고, `dpmpp2m (linspace, lambda_min_clipped=-5.1)`이 `ddim` 대비 3.84–6.96 FID 앞섰다. `blocks=3` + `logsnr_shift=-0.5` + `lr=4e-4` + `dropout=0.05` 결합이 20k dev-2k `54.63`을 기록했다.
