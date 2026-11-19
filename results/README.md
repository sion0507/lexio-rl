# results/

실행이 끝나면 `results/<실행 ID>/`에 결과 요약이 생긴다 (05-experiments.md 8절, D-28·D-50).

| 파일 | 만드는 곳 |
| --- | --- |
| `meta.json`, `curve.csv` | 스펙 3 실행기 (`lexio_rl.experiments.runner`) |
| `eval.csv`, `eval_deals.csv.gz` | 스펙 2 평가 하네스 (`lexio_rl.evaluation`) |
| `phase.csv`, `probe.csv` | 스펙 5 (예정) |

결과 폴더와 `experiments/runs.csv`를 함께 커밋·push한다. 모두 모아 표를 만들려면
`uv run --locked python -m lexio_rl.experiments aggregate`.
