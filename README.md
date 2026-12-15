# TriFace

2026-2학기 멀티모달인공지능특론 수업의 프로젝트입니다. 기말 과제에서 표준정규분포의 노이즈로부터 128×128 RGB 얼굴을 생성하는 Latent VAE, Latent Diffusion, Latent Flow Matching을 비교했습니다. 세 생성기는 무작위 초기화에서 학습하며, FFHQ의 채널 정규화 잠재 공간과 동결된 FLUX Autoencoder를 공유합니다.

![TriFace 정성평가용 생성 이미지. 위부터 Latent VAE, Latent Diffusion, Latent Flow Matching의 각 첫 6장](assets/qualitative-samples.jpg)

모델별 정성평가용 20장 중 파일 순서상 첫 6장입니다. 평가용 FID 10,000장과는 별도 시드를 사용했습니다.

## 최종 결과

FFHQ 학습 이미지 60,000장으로 학습한 뒤, 모델별 생성 이미지 10,000장을 FFHQ 테스트 참조 `60000–69999`와 비교했습니다. 아래는 clean-fid 0.1.35의 `clean` 모드와 표준 Inception-v3로 측정한 제출 FID입니다. NFE는 이미지 한 장당 생성기 평가 횟수입니다.

| 모델 | FID ↓ | 파라미터 | 업데이트 | 샘플링 | NFE |
| --- | ---: | ---: | ---: | --- | ---: |
| Latent VAE | 127.91 | 45.50M | 100,000 | 디코더 1회 | 1 |
| Latent Diffusion | 25.77 | 77.56M | 200,000 | DPM-Solver++ 2M linspace · 50단계 | 50 |
| Latent Flow Matching | **13.39** | 48.85M | 150,000 | Adams-Bashforth 2차 (`ab2`) quadratic-noise · 50단계 | 50 |

동결 FLUX AE의 파라미터와 공유 디코딩 호출은 표의 예산 집계에서 제외했습니다. Flow가 가장 낮은 FID(13.39)를 기록했고, VAE의 10,000장 생성은 54.8초로 가장 짧았습니다. 같은 RTX 5090 환경에서 Flow는 317.7초, Diffusion은 340.9초였습니다. 이 시간에는 FLUX 디코딩과 PNG 저장이 포함됩니다.

## 학습 레시피와 실험

| 모델 | 학습 목표와 설정 | 학습 시간 / 최대 할당 VRAM |
| --- | --- | ---: |
| VAE | 비대칭 인코더 → 1D 전역 `z=64` + StyleMappingMLP·AdaGN QK-Norm 디코더, β=0.01, KL warmup 10k, AdamW 3e-4 cosine, 배치 256, EMA 0.9995 | 1.22h / 4.44 GiB |
| Diffusion | Depth-3 ADM/EDM2 U-Net (`[176,320,416]`, `[16,8,4]` QK-Norm attention, 1/√2 skip scaling, dropout 0.05), shifted cosine(`logsnr_shift=-0.5`), unweighted ε-MSE, AdamW 4e-4 cosine, 배치 256, EMA 0.9997 | 9.39h / 9.89 GiB |
| Flow Matching | 11블록 LightningDiT (`dim=480`, 1×1 패치 256토큰, 2D RoPE, QK-Norm, SwiGLU, RMSNorm, U-ViT long skip), logit-normal(`μ=-0.5`), 직선 경로 속도 MSE, AdamW 3e-4 cosine, 배치 256, EMA 0.9997 | 6.02h / 17.88 GiB |

세 모델 모두 단일 RTX 5090에서 BF16으로 학습했습니다. 아키텍처·스케줄·하이퍼파라미터·50-NFE 솔버 선정은 학습 범위(`00000–59999`) 안에서 58,000장으로 학습하고 2,000장을 검증용으로 둔 개발 분할에서 수행했습니다(`docs/validation/development_comparisons.json`).

- **VAE**: 초기 시도인 32×8×8 공간 bottleneck 대신 1D 전역 `z=64, β=0.01`을 채택해 개발 FID를 142.16까지 낮췄으며, 디코더 dropout은 출력 분산을 축소해 FID를 악화(189.80)시켜 제외했습니다.
- **Diffusion**: 16채널 FLUX 잠재에서는 가중 손실(`p2`, `soft_min_snr`)보다 plain unweighted ε-MSE가 일관되게 우수했고, `dpmpp2m (linspace)`이 `ddim` 대비 3.84–6.96 개발 FID를 개선했습니다. `blocks=3`, `logsnr_shift=-0.5`, `lr=4e-4`, `dropout=0.05` 결합으로 20k 개발 FID 54.63을 달성했습니다.
- **Flow Matching**: 1×1 패치(256토큰) `LightningDiT` + U-ViT long skip + `logit_mean=-0.5` 조합이 20k 개발 FID 36.39를 기록했고, 50-step 가변 스텝 `ab2 (quadratic_noise)` 솔버가 35.24로 추가 개선했습니다.

초기 기준선 탐색(`spatial8`: 32×8×8 VAE 163.19 / 64.11M U-Net 41.20 / `patch=2` DiT 32.29 및 `tri_*` 단일 요인 비교)의 프리셋과 기록은 `configs/experiments/historical/`과 `docs/EXPERIMENT_PLAN.md`에 보존되어 있습니다. 제출 모델은 각 최종 레시피의 마지막 EMA 가중치를 사용했습니다.

## 재현

Python 3.10 이상에서 CUDA에 맞는 PyTorch와 torchvision을 먼저 설치한 뒤, [FFHQ·동결 FLUX AE 준비](docs/DATA_PREPARATION.md)를 따릅니다.

```bash
pip install -r requirements.txt
python scripts/audit_config.py
python scripts/prepare_latents.py --config configs/submission/vae.yaml
for model in vae diffusion flow; do
  python scripts/train.py --config "configs/submission/$model.yaml"
done
```

[이미지 생성·FID·진단 재현](submissions/README.md) · [구현 구조](docs/IMPLEMENTATION.md) · [연구 노트](docs/RESEARCH_NOTES.md) · [방법 출처](REFERENCES.md)
