# 스펙 4-2 PPO (#28)

## 구현 내용

- `training/ppo.py`의 `PPOTrainer`는 다른 학습기를 상속하지 않는 별도 학습기임(D-83). 1단계 공통 신경망(`network.py`, D-80)을 고치지 않고 그대로 씀.
  - 정책: 합법 행동 점수 f(o,a)의 softmax. 가치: 같은 상태 표현의 선형 헤드(`value_head`).
  - `legal_logits_and_values`가 미니배치의 상태를 한 번씩만 임베딩하고, 합법 행동 수가 다른 행을 `-inf`로 채워 한 번에 점수를 냄. 점수 계산식은 `score_actions`와 같음(상태 표현과 행동 표현의 내적).
- 자기대국: 한 신경망이 모든 좌석을 맡아 정책에서 샘플링함. 차례마다 상태, 합법 행동 특징, 고른 행동 인덱스, 샘플링할 때의 log π_old를 기록함(04 문서 3절의 저장 형식). 합법 행동 수가 다른 차례는 미니배치를 만들 때 패딩함. 라운드가 끝나면 좌석마다 마지막 차례에 그 좌석의 정규화 보상 R/c(3인 c = 384, D-58)를 붙임.
- 업데이트: `rounds_per_update` 라운드가 모이면(그 실행의 마지막 라운드에서는 덜 찼어도) 다음 순서로 함. 끝나면 데이터를 버림.
  1. 모은 데이터 전체의 V_old를 θ_old로 한 번 계산함(롤아웃 중에는 업데이트가 없으므로 θ_old = 현재 모델). 기록한 log π_old는 같은 모델로 다시 계산한 값과 1e-5 안에서 같음(테스트로 확인).
  2. `gae_by_seat`: 좌석마다 자기 차례끼리만 이어 GAE를 계산함. γ = 1, 그 좌석의 마지막 차례 다음 가치는 0이고, 라운드 사이는 잇지 않음. 다른 좌석이 라운드를 끝내도 각 좌석의 마지막 차례가 종료임.
  3. `epochs`번 동안 `random.Random`으로 순서를 섞어 `minibatch_size`씩 `ppo_loss`를 계산함. advantage를 미니배치마다 정규화하고(표본 표준편차, 분모 std + 1e-8, 표본 1개면 생략), 손실은 clip 목적 + c_v·가치 MSE − β·엔트로피(합법 행동만). 그다음 gradient norm을 `max_grad_norm`으로 자르고 Adam으로 갱신함.
- value clipping, 학습률·clip 감소, KL 조기 종료는 쓰지 않음(D-84). 고정값의 출처는 D-82.
- 행동 샘플링은 torch 난수가 아닌 `random.Random` 하나로 함(`sample_index`). 학습 중에는 학습기의 난수를 쓰고, 평가 때는 하네스가 좌석마다 준 난수를 씀.

## 평가와 기록 (D-85, D-89)

- 주 결과(D-89): `PPOArgmaxAgent`(이름 `PPO-argmax`)가 확률이 가장 높은 행동을 고름. `PPOTrainer.agent_factory()`가 이 에이전트를 돌려주므로 학습 곡선과 최종 평가가 모두 argmax임.
- 보조 결과: `PPOAgent`(이름 `PPO`)가 정책에서 샘플링함. 하네스의 난수만 쓰므로 같은 체크포인트는 같은 평가 결과를 냄. 실행기를 고치지 않고 평가만 하는 실행 줄로 만듦(`trainer = "ppo_sample"`, `total_rounds = 0`, `depends_on`에 PPO 실행). `PPOSampleEvaluator`가 선행 실행의 최종 체크포인트(`ppo.pt`)를 불러와 평가함.
- 처음(D-33·D-85)에는 샘플링이 주, argmax가 보조였음. Q-09 PPO 진단 뒤 D-89로 바꿈([results/spec4-pre-tuning/](../results/spec4-pre-tuning/README.md) 4절).
- 업데이트마다 정책 손실, 가치 손실, 엔트로피, KL 근사, clip 비율, explained variance를 `results/<실행 ID>/ppo_stats.csv`에 남김(빠른 확인 모드는 `runs/quick/<실행 ID>/`). 같은 값은 상세 로그(`train_log.csv`)에도 `ppo_*` 이름으로 남음.
  - 학습기는 실행기가 넘긴 `log_dir`이 `RepoPaths.log_dir`와 같을 때만 그에 맞는 `RepoPaths.result_dir`를 찾아 씀. 그 밖의 `log_dir`(단위 테스트·스크립트)이면 결과 폴더에 쓰지 않음.
  - 중간 체크포인트에서 이어서 돌리면 그 뒤에 쓴 줄을 지우고 다시 씀. 합치기 스크립트는 이 파일을 읽지 않음(결과 파일 4개 검사에 영향 없음).

## 체크포인트

- 파일은 `ppo.pt`. 임시 파일에 쓴 뒤 바꿔 넣음(원자적 저장).
- 가중치, optimizer, Python·torch(·cuda·mps) 난수, 진행 카운터, 업데이트 전에 모아 둔 덜 찬 롤아웃까지 저장함. 그래서 `train(5)`와 `train(3) → 저장·불러오기 → train(1) → train(1)`의 결과가 비트 단위로 같음.
- options, 인원 수, `total_rounds`, algorithm이 다르면 불러오지 않음.
- on-policy라 리플레이 버퍼가 없으므로, 최종 체크포인트는 가중치와 optimizer 정도로 작음.

## 테스트

`tests/test_ppo.py` (순수 함수)

- 배치 점수가 상태별 `score_actions`·`state_value`와 같고, 패딩 자리의 확률이 0이고, 합법 행동의 확률 합이 1임
- 손으로 계산한 GAE(좌석 두 개가 섞인 궤적, 다른 좌석이 라운드를 끝낸 경우), λ = 1이면 MC 리턴과 같음, 실제 렉시오 라운드에서 좌석별 독립 계산과 같음, 라운드 사이를 잇지 않음, 끝나지 않은 좌석은 거부함
- 엔트로피는 합법 행동만으로 계산하고 합법 행동이 하나면 0임. 패딩 때문에 NaN gradient가 생기지 않음
- 첫 미니배치의 확률 비 1과 정규화된 advantage, clip 목적의 손 계산, 표본 1개 미니배치
- c_v는 가치 헤드에만, β는 정책 쪽에만 gradient를 바꿈
- 샘플링은 같은 난수면 같은 결과이고 `random()`을 한 번만 쓰며 torch 난수를 건드리지 않음. 빈도는 softmax와 맞음
- 상대 패만 바꾸면 logits·가치가 같음

`tests/test_ppo_trainer.py` (학습기)

- 필수 옵션 누락, Q 계열 키, 잘못된 값을 거부함
- 자기대국 기록(모든 좌석, 마지막 차례 보상, 보상 합 0)
- 업데이트 횟수 = epoch × 미니배치 수, 업데이트 뒤 데이터 폐기, 마지막 덜 찬 롤아웃도 학습함
- 덜 찬 롤아웃 중간의 비트 단위 재개, 다른 설정·길이·알고리즘 체크포인트 거부, NaN 거부
- 평가 에이전트(argmax·샘플링, 학습기의 평가 에이전트는 argmax), 실제 Random·Greedy·동결 Smart 평가, 샘플링 평가기, 스펙 3 빠른 실행 결과 검증(`scripts/verify_ppo_smoke.py`)

`tests/test_ppo_run_id.py`

- 실제 스펙 3 명령줄에서 4라운드 연속 실행과 비교함. 비교 대상은 업데이트 뒤 `ppo_stats.csv`를 쓴 다음, 다음 체크포인트 전에 중단했다가 같은 실행 ID로 재개한 실행임. 이때 롤아웃은 3라운드, 체크포인트는 2라운드마다라서 덜 찬 롤아웃이 체크포인트에 들어감. 최종 체크포인트, `ppo_stats.csv`, 학습 곡선, 평가 결과가 같음(결정 시간 제외)

## 실행 방법

```sh
uv sync --locked --extra cpu
uv run --locked --extra cpu pytest -q tests/test_ppo.py tests/test_ppo_trainer.py tests/test_ppo_run_id.py
uv run --locked --extra cpu python -m lexio_rl.experiments run SMOKE-ppo-smoke-s0 --quick --fresh
uv run --locked --extra cpu python scripts/verify_ppo_smoke.py
```

## 잠정 사항

- smoke 설정(`configs/ppo-smoke.toml`)은 개발 확인용임. 학습량(Q-09)은 정해지지 않았고(파일럿 측정은 [results/spec4-pre-tuning/](../results/spec4-pre-tuning/README.md)), `rounds_per_update`는 빠른 확인이 2라운드라 2로 둠(본 실험은 D-84의 64). 튜닝이나 성능 비교는 하지 않았음.
- 04 문서 7절의 "배치 크기 공통"은 Q 계열 세 방법끼리의 공통으로 정함. PPO `minibatch_size` 256과 Q 계열 `batch_size` 32는 맞추지 않음(D-87).
- 가치 손실 계수 c_v는 0.5 → 288로 바뀜(D-88). R/384 보상에서 c_v 0.5로는 explained variance가 0 근처에 머물렀음([results/spec4-pre-tuning/](../results/spec4-pre-tuning/README.md) 4절). smoke 설정(`configs/ppo-smoke.toml`)의 `value_coef` 0.5는 실행 체계 확인용이라 그대로 둠. 튜닝 설정 파일은 288을 씀.
- β 튜닝 설정(D-21)과 선별 실행 줄은 D-91로 추가함(`configs/s1-ppo-base.toml` → `ppo-ent000-screen` 등).
