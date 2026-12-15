# TriFace 실행 검증

## 최종 제출 릴리스 검증

정본 제출 설정(`configs/submission/{vae,diffusion,flow}.yaml`)은 단일 RTX 5090에서 full-60k 잠재 캐시(`00000–59999`)로 무작위 초기화부터 학습하고, 과제 링크의 FFHQ 테스트 원본(`60000–69999`) 10,000장 통계와 `clean-fid`(`clean` 모드, 표준 Inception-v3)로 평가했다.

| 모델 | 정본 설정 | 파라미터 (상한) | 업데이트 | 추론 솔버 (실제 NFE) | 최종 10k FID |
|---|---|---:|---:|---|---:|
| Latent VAE | `configs/submission/vae.yaml` | 45,495,688 (≤ 50M) | 100,000 | 1-pass decoder (1) | **127.91** |
| Latent Diffusion | `configs/submission/diffusion.yaml` | 77,555,252 (≤ 80M) | 200,000 | `dpmpp2m` 50 `linspace` (50) | **25.77** |
| Latent Flow Matching | `configs/submission/flow.yaml` | 48,845,016 (≤ 50M) | 150,000 | `ab2` 50 `quadratic_noise` (50) | **13.39** |

- 보고서(`submissions/report.pdf`, 8쪽, 11pt 본문)와 5종 ZIP 아카이브(`submissions/packages/`)는 검증된 10,000장 FID PNG, 독립 20장 정성 PNG, 체크포인트 3개, TensorBoard/JSONL 학습 로그, 8×10 보간·최근접 8쌍 진단 및 최종 FID 영수증의 SHA-256 지문을 교차 검증한다.
- CPU 회귀 테스트(`python -m pytest -q`): 전체 **285 passed** (설정, 모델 상한/초기화, 수치/정규화, 재개, 50-NFE 솔버, clean-fid 평가, 보고서 및 제출 패키징 검증). [최신 pytest 기록](validation/pytest.txt)
- 설정 감사(`python scripts/audit_config.py`): 기본 preset (`configs/{vae,diffusion,flow}.yaml`) 및 최종 제출 preset (`configs/submission/{vae,diffusion,flow}.yaml`) 모두 파라미터 상한·NFE·effective batch 검증 통과.

## 이전 탐색 기준선 검증 기록 (2026-12-01)

초기 기준선 탐색(`spatial8` 릴리스: 최종 10k FID VAE 163.19, Diffusion 41.20, Flow 32.29; 프리셋은 `configs/experiments/historical/`에 보관) 단계에서 수행한 인프라·재개·매니페스트 재현 검증 기록이다. CPU 회귀는 Python 3.12.13, PyTorch 2.8.0+cu128 및 diffusers 0.35.1에서 실행했다.

| 항목 | 결과 | 실행 범위 |
|---|---|---|
| `python -m pytest -q` | **184 passed** | 59.96s, upstream diffusers/NumPy 호환 경고 20건. 설정, 수치, cache/checkpoint 재개, planner/runner, 진단, 평가와 패키징 |
| `python -m compileall -q src scripts tests` | 통과 | 소스, CLI 및 테스트 |
| CLI `--help` | **15/15** | 스크립트 진입점 및 experiment 서브커맨드 7개 |
| `python scripts/audit_config.py` | **3/3** | VAE 46,901,840, diffusion 64,110,416, flow 48,248,384 parameters. 기본 NFE 1/50/50. 세 full-60k preset의 final preflight 통과 |
| 개발 입력 | 통과 | 고정 FLUX로 실제 FFHQ 학습 이미지 8장 왕복. GPU0에서 58k/2k cache와 내부 Inception 참조 생성 |
| 실측 benchmark | **3/3** | GPU0 BF16, 모델별 50 warmup + 200 성공 update와 16 PNG clean-FID. 보수적 VAE 18.67, diffusion 3.95, flow 7.55 updates/s |
| GPU0 Runner | 통과 | Core 7개 trial 계획 봉인 및 dry-run. 별도 smoke Flow가 중단된 뒤 step 4에서 재개해 48 updates 완료. 완료 재호출은 추가 subprocess 0회 |
| GPU0 sampler 재사용 | 통과 | 동일 EMA checkpoint의 Heun 12 / Euler 24가 각각 실제 24 NFE. 학습 dispatch 0회. `compare`와 EMA Flow 진단 실행 |
| 평가·제출 통합 | 합성 회귀 통과 | 10,000장 평가 경로, 정확한 FID 30,000장과 정성 60장, 필수 evidence 및 ZIP 해시 검증 |

실제 GPU0 smoke는 Flow 기본 solver 및 두 재사용 solver의 개발 PNG 세트 3개를 각 16장씩 평가했다. 해당 receipt는 실행 경로 검증용이다. 로컬 실행 증거는 `artifacts/dev/integration/`에 보관한다. [이전 CPU·CLI 기준 기록](validation/pytest.txt)

## 실험과 최종 FID

최종 학습은 full-60k 캐시를 사용한다. 모델별 PNG 10,000장을 지정된 FFHQ 테스트 10,000장의 통계와 clean-fid로 비교해 최종 FID를 계산한다. 제출에는 평가와 동일한 PNG, 체크포인트, 필수 진단, 4–8페이지 보고서를 사용한다. 보고서의 11pt 본문과 필수 내용은 사람이 확인한다.
