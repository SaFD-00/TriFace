# TriFace 실행 검증

## 제출 릴리스 검증

spatial8 릴리스의 최종 clean-fid 결과는 모델별로 검증된 평가 PNG 10,000장과 과제 링크의 FFHQ 테스트 참조(`60000–69999`)에 연결된다. 보고서와 ZIP은 이 증거에서 만들며 보고서 지문, 샘플 PNG 60장, 체크포인트 3개, 학습 로그와 진단을 함께 검사한다.

기존 Flow 체크포인트의 생성 매니페스트 재현 검증은 RTX 5090에서 같은 정성평가 이미지 20장을 만들고 SHA-256 및 실제 50 NFE를 확인한다. 보고서의 곡선은 TensorBoard 재개 이벤트를 반영하고 학습 JSONL과 대조한다. [제출 릴리스 재현](../submissions/README.md)

## 개발 실행 기준 — 2026-12-01

실행 검증은 소스 `84f848b`를 기준으로 수행했다. CPU 회귀는 CUDA를 숨긴 Python 3.12.13, PyTorch 2.8.0+cu128 및 diffusers 0.35.1에서 실행했다. CUDA 검증은 물리 GPU0의 RTX 5090 UUID만 노출했다.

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
