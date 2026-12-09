# TriFace 생성과 평가 재현

[README](../README.md)의 설치, 데이터 준비, `configs/submission/` 학습을 완료하면 모델별 `final.pt`를 사용해 릴리스와 같은 레시피를 실행할 수 있습니다. `last.pt`에는 훈련을 재개할 optimizer, EMA, RNG 상태가 들어 있습니다. 아래 생성·평가에는 `final.pt`를 사용합니다.

## 10,000장 생성과 FID

모델을 재학습했다면 생성 출력과 참조 통계에는 새 경로를 사용합니다. 아래 명령은 기본 학습 출력 경로를 사용합니다.

```bash
declare -A RUN=([vae]=final_spatial8 [diffusion]=final [flow]=final_q4)
REFERENCE=artifacts/inputs/ffhq_fid_reference
python scripts/make_fid_reference.py --out "$REFERENCE"

for model in vae diffusion flow; do
  ckpt="submissions/checkpoints/$model/${RUN[$model]}/final.pt"
  python scripts/sample.py --checkpoint "$ckpt" --purpose fid
  python scripts/sample.py --checkpoint "$ckpt" --purpose qualitative
  python scripts/evaluate_fid.py \
    --generated "submissions/fid/$model" \
    --stats "$REFERENCE/statistics.npz" \
    --final-reference "$REFERENCE/reference.json"
  python scripts/diagnostics.py --checkpoint "$ckpt"
done
```

참조 통계에는 FFHQ 테스트 ID `60000–69999`만 사용합니다. FID는 모델별로 필터링 없이 저장한 RGB 8-bit PNG 10,000장을 사용합니다. 정성평가 출력은 모델당 별도 20장입니다. 진단은 8×10 가우시안 보간과 생성 이미지의 잠재 특성에 가장 가까운 학습 이미지 8쌍을 저장합니다.

## 제출 체크포인트로 정성 이미지 재생성

원 체크포인트를 가지고 있다면 해당 모델의 [정성 이미지 매니페스트](../manifests/)로 샘플러, NFE, 배치와 시드를 재생합니다. 실행기는 체크포인트를 SHA-256으로 확인합니다. 아래 `CHECKPOINT`에 실제 Flow 체크포인트 경로를 지정합니다.

```bash
python scripts/sample.py \
  --checkpoint "$CHECKPOINT" \
  --generation-manifest manifests/flow_qualitative.json \
  --ae-local-path artifacts/inputs/flux_vae \
  --out artifacts/replay/flow-qualitative
```

FID용 기본 시드는 `314159`, 정성평가용 기본 시드는 `271828`입니다. 생성 매니페스트의 개별 PNG 해시로 출력의 바이트 일치 여부를 비교할 수 있습니다.

## 수업 제출물

iCampus용 제출 ZIP에는 소스 코드, 4–8쪽 PDF 보고서, 정성평가 이미지 60장이 들어갑니다. Drive 제출물은 최종 체크포인트 ZIP과 FID 평가에 사용한 생성 PNG 30,000장의 ZIP입니다.
