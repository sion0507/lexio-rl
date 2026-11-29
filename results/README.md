# results/

실행이 끝나면 `results/<실행 ID>/`에 결과 요약이 생긴다 (05-experiments.md 8절, D-28·D-50).

| 파일 | 만드는 곳 |
| --- | --- |
| `meta.json`, `curve.csv` | 스펙 3 실행기 (`lexio_rl.experiments.runner`) |
| `eval.csv`, `eval_deals.csv.gz` | 스펙 2 평가 하네스 (`lexio_rl.evaluation`) |
| `phase.csv`, `probe.csv` | 스펙 5 (예정) |

결과 폴더와 `experiments/runs.csv`를 함께 커밋·push한다. 모두 모아 표를 만들려면
`uv run --locked python -m lexio_rl.experiments aggregate`.
파일이 빠졌거나 완료되지 않은 폴더는 이유와 함께 건너뛰고, 같은 실험·설정·시드가 두 번 있으면 표를 만들지 않는다 (D-78).
완료된 결과 폴더는 실행기가 덮어쓰지 않는다 (D-76).

## 보완 실험 요약 폴더

실행 ID 폴더가 아닌, 여러 실행을 묶은 요약·탐색 실험 폴더. 실험 코드는 main에 없고 로컬 브랜치에 있다(D-125).

| 폴더 | 내용 |
| --- | --- |
| [x2-oracle-input-ablation/](x2-oracle-input-ablation/) | Oracle 상대 패 입력 제거 진단 (D-112~D-114) |
| [x2-long/](x2-long/README.md) | 긴 학습 보완 (D-116·D-118) |
| [x2-rollout/](x2-rollout/README.md) | 롤아웃 진단·수읽기 층 회수율 (D-119·D-121·D-123·D-124) |
| [x2-v2a/](x2-v2a/README.md) | 구조 실험 V2a (D-120·D-122) |
| [x3-wta/](x3-wta/README.md) | 승자 중심 정산에서 상대 패 정보 가치 (#64, D-135~D-137) |

