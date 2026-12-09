# TriFace

2026-2학기 멀티모달인공지능특론 수업의 프로젝트입니다. 기말 과제에서 표준정규분포의 노이즈로부터 128×128 RGB 얼굴을 생성하는 Latent VAE, Latent Diffusion, Latent Flow Matching을 비교했습니다. 세 생성기는 무작위 초기화에서 학습하며, FFHQ의 채널 정규화 잠재 공간과 동결된 FLUX Autoencoder를 공유합니다.

![TriFace 정성평가용 생성 이미지. 위부터 Latent VAE, Latent Diffusion, Latent Flow Matching의 각 첫 6장](assets/qualitative-samples.jpg)

모델별 정성평가용 20장 중 파일 순서상 첫 6장입니다. 평가용 FID 10,000장과는 별도 시드를 사용했습니다.

## 최종 결과

FFHQ 학습 이미지 60,000장으로 학습한 뒤, 모델별 생성 이미지 10,000장을 FFHQ 테스트 참조 `60000–69999`와 비교했습니다. 아래는 clean-fid 0.1.35의 `clean` 모드와 표준 Inception-v3로 측정한 제출 FID입니다. NFE는 이미지 한 장당 생성기 평가 횟수입니다.

| 모델 | FID ↓ | 파라미터 | 업데이트 | 샘플링 | NFE |
| --- | ---: | ---: | ---: | --- | ---: |
| Latent VAE | 163.19 | 46.90M | 100,000 | 디코더 1회 | 1 |
| Latent Diffusion | 41.20 | 64.11M | 200,000 | DDIM leading · 50단계 | 50 |
| Latent Flow Matching | **32.29** | 48.25M | 400,000 | Heun quadratic-noise · 25단계 | 50 |

동결 FLUX AE의 파라미터와 공유 디코딩 호출은 표의 예산 집계에서 제외했습니다. Flow가 가장 낮은 FID를 기록했고, VAE의 10,000장 생성은 76.0초로 가장 짧았습니다. 같은 RTX 5090 환경에서 Diffusion은 310.7초, Flow는 190.5초였습니다. 이 시간에는 FLUX 디코딩과 PNG 저장이 포함됩니다.

## 학습 레시피와 실험

| 모델 | 학습 목표와 설정 | 학습 시간 / 최대 할당 VRAM |
| --- | --- | ---: |
| VAE | 32×8×8 잠재, β=0.5, KL warmup 20k, AdamW 2e-4, 배치 128, EMA 0.999 | 1.41h / 1.36 GiB |
| Diffusion | 시간 조건부 U-Net, cosine noise schedule, ε-MSE, AdamW 1e-4, 배치 256, EMA 0.9999 | 13.20h / 1.82 GiB |
| Flow Matching | 10블록 Transformer, 2×2 패치, logit-normal 시간 샘플링, 직선 경로의 속도 MSE, AdamW 1e-4, 배치 256, EMA 0.9999 | 12.24h / 1.54 GiB |

세 모델 모두 훈련별 RTX 5090 한 대에서 BF16을 사용했습니다. 개발 단계에서는 학습 범위 안에서 58,000장으로 학습하고 2,000장을 검증용으로 사용했습니다. VAE는 같은 β=0.5에서 4×4 대신 8×8 잠재 배치를 썼을 때 개발 FID가 214.81에서 205.70으로 낮아졌습니다. 같은 Flow 개발 체크포인트를 50 NFE로 평가했을 때 균등 간격 Heun은 124.03, 노이즈 쪽에 스텝을 더 배정한 Heun은 122.60이었습니다. 제출 모델은 각 레시피의 최종 EMA 가중치를 사용했습니다.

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

[이미지 생성·FID·진단 재현](submissions/README.md) · [구현 구조](docs/IMPLEMENTATION.md) · [방법 출처](REFERENCES.md)
