# 스펙 4-4 Q-learning (#30)

## 구현 내용

- `training/q_learning.py`의 `QLearningTrainer`는 4-3의 `TDTrainer`를 그대로 물려받음. 좌석별 전이 수집, ε-greedy, FIFO 버퍼, 미니배치 MSE, 타깃망 갱신 주기, 체크포인트 저장·재개는 SARSA와 같은 코드임.
- 바뀌는 것은 `_targets` 하나임. γ = 1에서 같은 좌석의 다음 차례 합법 행동 중 **타깃망**의 최대 Q를 목표값으로 씀 (D-20). 다음 차례 전에 라운드가 끝난 전이는 정규화된 최종 보상(R/384, D-58)만 쓰고 타깃망을 부르지 않음.
- 최대값 후보는 수집할 때 기록한 다음 차례의 합법 행동 목록(`next_legal_actions`)뿐임. 불법 행동은 후보에 들어가지 않음.
- 배치 안의 다음 상태는 한 번씩만 임베딩하고, 각 상태의 합법 행동 점수를 `scatter_reduce(amax)`로 행마다 따로 최대값을 냄. 계산식은 `score_actions`와 같음(상태 표현과 행동 표현의 내적).
- 평가 에이전트 `QLearningAgent`(이름 `Q-learning`)는 탐색 없는 greedy이고 난수를 쓰지 않음.
- 체크포인트 파일은 `q_learning.pt`. 형식은 SARSA와 같고 `algorithm` 필드로 구분하므로 SARSA 체크포인트를 Q-learning으로 잘못 불러오면 실패함.
- 실행기 등록 이름은 `q_learning`, 개발용 설정은 `configs/q-learning-smoke.toml`, 실행 ID는 `SMOKE-q-learning-smoke-s0`.

## 테스트

`tests/test_q_learning.py`

- 실제 렉시오 전이에서 다음 행동으로 가장 낮은 Q 행동을 골랐을 때, Q-learning 목표값은 합법 행동의 최대 타깃 Q이고 SARSA 목표값은 고른 행동의 Q여서 둘이 다름
- 목표값은 온라인망이 아닌 타깃망으로 계산하고 gradient가 없음
- 가장 높은 점수의 행동을 합법 목록에서 빼면 최대값도 그 행동을 제외하고 계산됨
- 종료 전이는 타깃망을 부르지 않음. 합법 행동 수가 다른 행과 종료 행을 섞은 배치에서도 행마다 독립된 최대값이 나옴
- 실제 자기대국 수집, 타깃망 갱신 시점, 학습기 수준 4 = 2 + 저장·로드 + 2 비트 단위 재개, 실제 Random·Greedy·동결 Smart 평가, 스펙 3 빠른 실행 결과 검증(`scripts/verify_q_learning_smoke.py`)

`tests/test_q_methods_run_id.py` (MC Q와 Q-learning 공통)

- 실제 스펙 3 명령줄에서 실행 ID로 4라운드 연속 실행과, 2라운드 뒤 중단 → 같은 실행 ID로 재개한 실행을 비교함. 최종 체크포인트(가중치·옵티마이저·버퍼·난수·진행 상태)가 비트 단위로 같고, 학습 곡선과 최종 평가 점수가 같음(결정 시간 제외)
- 스펙 4-1(MC Q)에는 학습기 수준 재개 테스트만 있었으므로 이 테스트가 4-1의 "실행 ID로 재현하고 연속 실행과 대조" 기준도 채움

## 실행 방법

```sh
uv sync --locked --extra cpu
uv run --locked --extra cpu pytest -q tests/test_q_learning.py tests/test_q_methods_run_id.py
uv run --locked --extra cpu python -m lexio_rl.experiments run SMOKE-q-learning-smoke-s0 --quick --fresh
uv run --locked --extra cpu python scripts/verify_q_learning_smoke.py
```

## 잠정 사항

- 빠른 확인 설정값은 SARSA 개발용 설정과 같음. Q-09(학습량), Q-18(버퍼·타깃 갱신 주기·업데이트 횟수·배치)은 아직 정해지지 않았고, 튜닝이나 성능 비교는 하지 않았음.
- ε은 그 실행의 `total_rounds`를 기준으로 줄어들고(D-79), 체크포인트에 `total_rounds`가 남아 다른 길이로 재개하면 멈춤. 이 동작은 `TDTrainer`에서 물려받음.
