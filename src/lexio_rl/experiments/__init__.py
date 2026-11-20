"""스펙 3. 실험 실행 체계.

실행 ID 하나로 학습·평가를 돌리고, `results/<실행 ID>/`에 정해진 형식으로 결과를 남기고,
모든 결과를 모아 표와 95% 신뢰구간을 낸다 (05-experiments.md 8절, D-28).

파일 안내
| 파일 | 하는 일 |
| --- | --- |
| paths.py | 저장소 안의 폴더 위치 (절대 경로 금지 규칙) |
| run_list.py | 실행 목록 `experiments/runs.csv` 읽기·검사·상태 바꾸기 |
| config.py | 설정 파일 `configs/*.toml` 읽기 |
| environment_info.py | 장치(GPU/CPU) 자동 선택, 시드 고정, git·OS 정보 |
| checkpoints.py | 체크포인트 저장 위치 (Q-16이 정해지면 여기만 바꾸면 됨) |
| recorder.py | 상세 로그를 CSV로 남기는 기록 인터페이스 (D-54) |
| results.py | meta.json, curve.csv 쓰기 |
| interfaces.py | 학습기(Trainer)·평가기(Evaluator) 약속 |
| evaluation_adapter.py | 스펙 2의 평가 하네스를 평가기 약속에 맞춰 부르는 어댑터 |
| fake.py | 테스트·빠른 확인용 가짜 학습기와 가짜 평가기 |
| registry.py | 학습기 이름 → 학습기, 상대 이름 → 상대 에이전트 |
| runner.py | 진입점: 실행 ID 하나로 전체를 돌림 |
| aggregate.py | 합치기: results/를 모두 읽어 표와 신뢰구간을 냄 |
| cli.py | 명령줄 (`python -m lexio_rl.experiments ...`) |
"""
