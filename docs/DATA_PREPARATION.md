# TriFace 데이터 준비

TriFace의 입력은 과제 PDF에서 정한 FFHQ 썸네일과 동결 FLUX AE다. 두 입력은 `artifacts/inputs/`에 둔다. `scripts/make_fid_reference.py`로 지정된 테스트 이미지의 clean-fid 참조 통계를 계산해 `artifacts/inputs/ffhq_fid_reference/`에 보관한다.

| 로컬 경로 | 용도 |
|---|---|
| `artifacts/inputs/ffhq/thumbnails128x128/` | NVLabs 원본 128×128 PNG. `00000`–`59999`는 학습, `60000`–`69999`는 공식 FID 참조 범위 |
| `artifacts/inputs/ffhq/thumbnails128x128.zip` | NVLabs 썸네일 원본 묶음 |
| `artifacts/inputs/ffhq/ffhq-dataset-v2.json` | 원본 이미지 크기와 파일별 MD5를 대조하는 NVLabs 메타데이터 |
| `artifacts/inputs/flux_vae/` | `diffusers/FLUX.1-vae`의 고정 revision `c7628b9ba6c70ff093547d67f5ea12f52ed8ae10`에 있는 AE 설정과 Safetensors |
| `artifacts/inputs/verified_inputs.json` | 로컬에 준비한 파일의 체크섬과 검증한 이미지 수, ID 범위 |

`configs/base.yaml`의 `data.root`와 `ae.local_path`는 위 썸네일 디렉터리와 AE 디렉터리를 사용한다. 잠재 캐시와 정규화 통계는 학습 ID 범위에서 준비한다. 테스트 참조 이미지의 용도는 표준 Inception-v3 피처 평균과 공분산을 계산하는 최종 FID 평가에 한정한다.

`prepare_latents.py`는 학습 범위의 ID 및 RGB 파일 내용, 잠재 배열과 통계, 고정 FLUX 파일 해시를 캐시 매니페스트에 기록한다. 개발 참조 생성과 최근접 이웃 진단은 해당 캐시의 RGB 해시를 확인한다. 경로 변경 시 동일한 파일을 사용할 수 있다. 검증 해시가 없는 구형 캐시와 체크포인트는 새 경로에서 캐시 생성과 학습을 다시 한다.

이 체크아웃에서는 PNG 70,000장의 ID, 128×128 RGB 8-bit 헤더, 파일별 MD5를 NVLabs 메타데이터와 대조했다. FLUX AE 설정과 가중치는 고정 revision의 파일 해시와 일치했다.

새 체크아웃에서는 프로젝트 루트에서 원본 파일을 내려받는다. 아래 명령은 입력 파일만 준비한다. [NVLabs FFHQ 원본](https://github.com/NVlabs/ffhq-dataset) · [FLUX.1-vae 고정 revision](https://huggingface.co/diffusers/FLUX.1-vae/tree/c7628b9ba6c70ff093547d67f5ea12f52ed8ae10)

```bash
mkdir -p artifacts/inputs/{ffhq,flux_vae}
uvx gdown 1Wrr6qZA1Tr6r9edNL2nSxnwopMW1n6pR -O artifacts/inputs/ffhq/thumbnails128x128.zip
uvx gdown 16N0RV4fHI6joBuKbQAoG34V_cQk7vxSA -O artifacts/inputs/ffhq/ffhq-dataset-v2.json
hf download diffusers/FLUX.1-vae config.json diffusion_pytorch_model.safetensors \
  --revision c7628b9ba6c70ff093547d67f5ea12f52ed8ae10 --local-dir artifacts/inputs/flux_vae
```

원본 묶음과 가중치의 SHA-256, 메타데이터의 MD5를 대조한 뒤 새 디렉터리에 ZIP을 해제한다.

```bash
sha256sum artifacts/inputs/ffhq/thumbnails128x128.zip \
  artifacts/inputs/flux_vae/diffusion_pytorch_model.safetensors
md5sum artifacts/inputs/ffhq/ffhq-dataset-v2.json
python -m zipfile -e artifacts/inputs/ffhq/thumbnails128x128.zip artifacts/inputs/ffhq
```

- FFHQ ZIP SHA-256 `ef9fd4b39922cf599c6446e45b03b334824c6ce19b4b8bdf7aee6d06df355f3f`
- FFHQ 메타데이터 MD5 `425ae20f06a4da1d4dc0f46d40ba5fd6`
- FLUX AE 설정 SHA-256 `bc1e208f414a315365fbecf426838f43b87c9d5c051219e0968a56e2644b2998`
- FLUX AE 가중치 SHA-256 `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3`

원본 데이터와 가중치는 로컬 입력으로 관리한다. iCampus 및 지정된 Drive 폴더에 들어가는 파일은 [제출 안내](../submissions/README.md)의 과제 산출물이다.
