# Lexio RL

불완전 정보 게임 렉시오에서의 강화학습: 학습 방법 비교와 상대 패 추론을 통한 성능 향상.

- Q1. 같은 조건(신경망, 학습량, 튜닝 기회)에서 PPO, MC Q, SARSA, Q-learning 중 어느 방법이 가장 좋은가?
- Q2. 가장 좋은 방법에 상대 패 추론(규칙 필터 → 분류 모델 → VAE → 수읽기)을 한 수준씩 붙이면 각 belief 수준이 얼마나 기여하는가?

## 문서

| 문서 | 내용 |
| --- | --- |
| [CONTEXT.md](CONTEXT.md) | 용어집: 문서·코드·이슈에서 쓰는 표준 용어와 피할 표현 |
| [docs/proposal.md](docs/proposal.md) | 연구 계획서 (정산 규칙 정정 반영) |
| [docs/decisions.md](docs/decisions.md) | 확정·잠정 결정과 미결정 사항 |
| [docs/spec-breakdown.md](docs/spec-breakdown.md) | 구현을 `/to-spec` 단위 7개로 나눈 계획과 순서 |
| [docs/2026-11-18-changes-since-draft.md](docs/2026-11-18-changes-since-draft.md) | 제안서 초안만 읽은 팀원용: 초안 이후 바뀐 점·확정된 점·미정인 점 |
| [docs/2026-11-18-design-review.md](docs/2026-11-18-design-review.md) | 2026-11-18 설계 점검에서 새로 정한 것 요약 (D-29~D-45) |
| [docs/spec/01-game-rules.md](docs/spec/01-game-rules.md) | 렉시오 규칙 (제작사 공식 규칙 기준) |
| [docs/spec/02-environment.md](docs/spec/02-environment.md) | 학습 환경: 에피소드, 관측, 행동, 보상 |
| [docs/spec/03-belief.md](docs/spec/03-belief.md) | belief 수준 (B0~B4, Oracle)과 각 모듈의 학습 |
| [docs/spec/04-training.md](docs/spec/04-training.md) | 공통 신경망 구조와 PPO·MC Q·SARSA·Q-learning의 손실·목표값 |
| [docs/spec/05-experiments.md](docs/spec/05-experiments.md) | 1·2단계 실험 구성, 가설, 지표, 분석, 실험 분담과 결과 공유 |

## 실행 방법

Windows에서는 `winget install --id=astral-sh.uv -e`로 uv를 설치한다. macOS·Linux에서는 `curl -LsSf https://astral.sh/uv/install.sh | sh`를 실행한다. 다른 설치 방법은 [uv 공식 설치 문서](https://docs.astral.sh/uv/getting-started/installation/)를 참고한다.

저장소 루트에서 다음 명령을 실행한다. uv가 Python 3.13과 잠금 파일에 기록된 의존성을 준비하고 `lexio_rl` 패키지를 설치한다 ([D-53·D-56](docs/decisions.md)). PyTorch는 extra로만 설치되므로 `--extra`를 꼭 붙인다. NVIDIA GPU(CUDA 13.2를 지원하는 드라이버)는 `cu132`, GPU가 없거나 macOS면 `cpu`를 쓴다. 한 번 설치한 뒤의 `uv run --locked`에는 붙이지 않아도 된다.

```sh
uv sync --locked --extra cu132    # 또는 --extra cpu
uv run --locked pytest
```

공개한 가중치로 실험 결과를 다시 확인하는 방법은 [REPRODUCE.md](REPRODUCE.md)에 있다.

`lexio_rl.LexioEnv`는 3·4·5인 라운드의 학습 환경이다. `reset(3, seed=42)`로 분배하거나 `reset(3, hands=...)`에 좌석 순서대로 타일 ID를 넘긴다. 타일 ID는 `(숫자 - 1) * 4 + 무늬`이며 무늬 번호는 구름·별·달·해 순서로 0부터 시작한다.

`legal_actions()`는 싱글·페어·트리플·5장 조합 중 현재 바닥에서 낼 수 있는 조합과 가능한 경우 패스를 반환한다. 각 행동에는 낼 타일, 조합 종류, 대표 숫자 서열, 낸 뒤 남는 장수가 인코딩되어 있다. [환경 명세 3절](docs/spec/02-environment.md#3-행동)

```python
from random import Random

from lexio_rl import LexioEnv

env = LexioEnv()
choices = Random(7)
env.reset(3, seed=42)

while True:
    result = env.step(choices.choice(env.legal_actions()))
    if result.done:
        print(result.scores, result.rewards)
        break
```

`current_player`와 관측의 `seat`는 0부터 시작하는 좌석 번호다. 관측의 `hand`는 그 좌석 손패의 60차원 배열이다. 라운드 중 `step`은 다음 좌석의 관측과 좌석별 0 보상을 반환한다. 종료 시에는 관측이 `None`이고, `scores`와 `rewards`에 각각 `2` 배수를 반영한 정산 점수와 정규화 보상이 좌석 순서대로 담긴다. [게임 규칙 5절](docs/spec/01-game-rules.md#5-점수-정산-d-58)

실험은 팀원 각자의 컴퓨터에 나눠 돌리고, 결과 요약을 `results/`에 커밋해 합친다 (D-28, 흐름과 결과 형식은 [05-experiments.md](docs/spec/05-experiments.md) 8절).

## 평가 하네스 (스펙 2-1, #9)

```python
from lexio_rl.agents import RandomAgent
from lexio_rl.evaluation import evaluate

metrics = evaluate(
    RandomAgent, [RandomAgent], "runs/random-evaluation",
    num_players=3, num_deals=10,  # 생략하면 3,334분배 × 3자리
)
print(metrics)
```

`lexio_rl.agents.Agent`는 `name`과 `select_action(observation, legal_actions, rng)`를 갖는 프로토콜이다. `rng`는 하네스가 주는 `random.Random`이며, 에이전트의 모든 확률적 선택에 이를 사용한다. 에이전트는 관측과 합법 행동만 받고 환경이나 상대 실제 패를 받지 않는다. 합법 행동 밖의 반환값은 `ValueError`로 평가를 중단한다. Random은 패스를 포함해 합법 행동 하나를 균등하게 고른다.

`evaluate`에는 평가 에이전트와 상대의 **생성 함수**를 넘긴다. 인자 없는 클래스나 `lambda: MyPolicy(checkpoint)`처럼 새 인스턴스를 만드는 함수를 쓸 수 있다. 각 라운드의 각 좌석에 독립 인스턴스를 만들므로 라운드 간 정책 상태가 남지 않는다. 생성 함수는 항상 같은 이름을 제공해야 하며, 상대 목록에서 이름은 고유해야 한다. 교차 대전은 두 생성 함수를 바꿔 별도 출력 폴더로 두 번 호출한다(D-51). Greedy·Smart와 Smart 동결은 아래 절을 참고한다.

평가 분배 ID는 0부터 시작한다. `evaluation_deal(id, num_players)`로 좌석별 고정 손패를 얻는다. `num_deals=N`이면 항상 앞쪽 N개를 사용하고, 각 분배에서 평가 에이전트를 0~N−1번 좌석에 한 번씩 앉힌다(여기서 좌석 수 N은 `num_players`). 패는 이동하지 않으며 구름 3 보유자가 선이 된다. 3·4·5인을 지원한다. 평가 시드 규칙과 학습 시드 예약 범위는 [D-63](docs/decisions.md)에 기록되어 있다.

출력 폴더에 UTF-8 CSV 두 개를 쓴다. 같은 이름의 기존 파일은 덮어쓴다.

| 파일 | 열 |
| --- | --- |
| `eval.csv` | `agent, opponent, rounds, mean_score, score_std, win_rate, decision_time_seconds` |
| `eval_deals.csv.gz` | `deal_id, seat, agent, opponent, score, rank, decision_count, decision_time_ns` |

점수는 환경이 반환한 배수 적용 후 정규화 전 점수다. 순위는 점수 내림차순의 공동 순위(1·2·2·4)이며, 1위 비율이 가장 먼저 패를 모두 턴 비율이다(D-58). `score_std`는 전체 평가 라운드 점수의 모집단 표준편차다. `decision_time_seconds`는 **평가 에이전트만**의 결정 시간 합을 그 결정 수로 나눈 초 단위 값이다. 라운드별 `decision_count`와 `decision_time_ns`로 이 값까지 재계산할 수 있다. `summarize_deals`는 단일 상대의 `DealResult` 목록을 집계한다.

행 순서는 상대 목록 순서 → 분배 ID → 평가 좌석 순서다. 재현성을 비교할 때 두 CSV의 시간 열만 제외한다(gzip은 풀어서 비교). gzip 헤더에는 실행 시각과 파일 경로를 넣지 않는다. 테스트는 `uv run --locked pytest tests/test_agents.py tests/test_evaluation.py`로 실행하며, GitHub Actions에서도 Python 3.13 잠금 의존성으로 전체 테스트를 실행한다.

## 공식 Smart: 동결된 SmartD-v1

```python
from lexio_rl.agents import SmartAgent, LegacySmartAgent

smart = SmartAgent()          # 승인된 SmartD-v1, 결과 이름은 Smart
legacy = LegacySmartAgent()   # 과거 D-44, 결과 이름은 SmartLegacy-D44
```

`SmartAgent()`는 프로젝트 리드가 승인한 **SmartD-v1**을 고정 설정으로 사용한다. 상대가 3장 이하인 비상 상황뿐 아니라 원본이 패스하고 합법 응답이 있는 경우에도 가장 낮은 합법 응답을 허용한다. `2` 보유에 따른 배수 정산 위험을 고려하되 즉시 종료 우선과 큰 일반 조합의 보존을 유지한다. 정책을 재설계하거나 임계값을 재튜닝하지 않았다.

- 동결 구현 commit: `c6d47669826b03af8065d9905f5be592354e1820`.
- 최종 규칙·승인·과거 실험의 추적 관계: [Smart 동결 기록](docs/smart-freeze.md), D-73. D-44는 대체됐고 Q-11은 해결됐다.
- 정식 상대 이름 `Smart`는 기존 실행 체계의 등록 경로 `lexio_rl.agents:SmartAgent`로 같은 정책을 불러온다. 향후 학습 코드도 위 public API를 사용한다.
- 과거 원본은 `LegacySmartAgent(opponent_threshold=3, own_threshold=4)`로 별도 재현할 수 있다. 원본 소스는 `_legacy_agents.py`에 바이트 내용 그대로 보존했다. 실험 모듈의 `OriginalSmartAgent`와 A/B/C/D도 원본을 참조한다.
- [과거 원본 실패](results/spec2-smart-freeze/README.md), [개선 실험 보고서](results/spec2-smart-improvement/README.md), 원본 CSV와 소스 지문은 역사적 기록으로 보존한다. 당시 문서의 승인 대기 상태는 2026-11-19 시점이다.
- `freeze_smart.py`는 과거 D-44 임계값 실험 재현용이며 공식 Smart를 새로 선택하거나 동결하는 진입점이 아니다. 과거 성능 실험 workflow는 수동 재현용으로만 보존했다.

현재 CI는 고정 분배(1510·3275 포함)의 행동열, 검증 당시의 보존 소스와 production의 행동 일치, 기존 main 실행 체계와의 호환성을 검사한다. 공식·확인 CSV의 Smart 관련 39,006라운드도 새 production 클래스로 재생하여 행동·점수·순위·결정 수를 대조한다. 이 검사는 재튜닝이나 새 평가 정의가 아니다. 과거 결과의 `SmartD-v1`와 production의 `Smart`는 이름만 다르며 이름은 RNG 키에 들어가지 않는다.

개발·확인 일정은 `evaluate(..., schedule=DEVELOPMENT_SCHEDULE)` 또는 `CONFIRMATION_SCHEDULE`처럼 명시적으로 사용한다. 생략하면 기존 공식 일정이 그대로다. 학습 시드·평가 분배·좌석 회전·D-58 정산은 바뀌지 않았다.

### 실험 실행 체계 (스펙 3)

실행 하나는 `experiments/runs.csv`의 한 줄(실험 × 설정 × 시드)이고, 하이퍼파라미터는 `configs/<설정>.toml`에서 읽는다. 저장소 루트에서 다음 명령을 쓴다.

```sh
uv run --locked python -m lexio_rl.experiments list --owner 이름          # 실행 목록, 결과 유무, 시작 가능 여부 (보기만)
uv run --locked python -m lexio_rl.experiments status                     # 상태별·담당자별 개수 (보기만)
uv run --locked python -m lexio_rl.experiments assign FAKE-fake-smoke-s0 이름   # 담당 적기 → runs.csv 커밋·push
uv run --locked python -m lexio_rl.experiments run FAKE-fake-smoke-s0 --quick  # 빠른 확인 모드 (결과는 runs/quick/)
uv run --locked python -m lexio_rl.experiments run FAKE-fake-smoke-s0          # 정식 실행 (결과는 results/FAKE-fake-smoke-s0/)
uv run --locked python -m lexio_rl.experiments aggregate                  # results/ 전체를 표와 95% 신뢰구간으로
```

- 실행 ID는 `<experiment>-<config>-s<seed>` 모양이다. 설정 파일은 `extends = "공통 설정 파일 이름"`으로 공통 값을 물려받고, 실험 값은 코드에 기본값이 없어 모두 설정 파일에 적는다 (D-75).
- 정식 실행 전에 환경 변수 `LEXIO_OWNER`에 실행 목록의 담당자 이름을 넣는다. 담당자가 다르거나 커밋 안 한 코드·설정 파일 변경이 있으면 시작하지 않는다 (`--ignore-owner`, `--allow-dirty`로 넘기면 meta.json에 남음, D-76).
- 정식 실행은 `results/<실행 ID>/`에 `meta.json`, `curve.csv`, `eval.csv`, `eval_deals.csv.gz`를 남기고 실행 목록의 상태를 `완료`로 바꾼다. 결과 폴더와 `experiments/runs.csv`를 커밋·push하면 된다.
- 중간에 멈추면 같은 명령으로 다시 실행해 마지막 중간 체크포인트부터 이어서 돈다 (D-77). `--fresh`는 미완료 결과를 `runs/<실행 ID>/replaced/`로 옮기고 처음부터 시작하며, 완료된 결과는 덮어쓰지 않는다.
- 선행 실행(`depends_on`)의 최종 체크포인트가 없으면 무엇이 먼저 필요한지 알려 주고 학습 전에 멈춘다.
- 체크포인트는 기본으로 `checkpoints/`(git 제외)에 쓴다. 환경 변수 `LEXIO_CHECKPOINT_DIR`로 공유 폴더를 가리킬 수 있다 다른 실행의 선행 조건이 되는 최종 체크포인트는 GitHub Release에 `<실행 ID>.zip`으로 올려 공유한다 (D-81).
- 평가는 스펙 2의 평가 하네스(`lexio_rl.evaluation`)를 부른다. 하네스가 없으면 정식 실행은 시작하지 않고, 빠른 확인 모드만 가짜 평가기로 파일 형식을 확인한다 (D-65).
- `SMOKE-rule-random-smoke-s0`는 학습 없이 Random 봇을 평가만 하는 스모크 실행이다. 실행 체계와 하네스가 실제 파일까지 맞물리는지 확인한다.
- 새 학습 방법은 `lexio_rl.experiments.interfaces.Trainer`를 구현해 `registry.py`의 `TRAINERS`에 등록하고 설정 파일의 `trainer`에 그 이름을 쓴다. 예시는 `fake.py`의 `FakeTrainer`.

## 문서 작성 규칙

- 결정이 생기면 `docs/decisions.md`에 번호(D-xx)를 붙여 기록하고, 관련 스펙 문서에서 그 번호를 참조한다
- 아직 정하지 않은 것은 `docs/decisions.md`의 미결정 사항(Q-xx)에 적고, 스펙에는 `확인 필요 (Q-xx)`로 표시한다
- 바뀐 결정은 지우지 않고 상태를 `변경됨`으로 바꾼 뒤 새 번호로 다시 적는다
- 용어는 [CONTEXT.md](CONTEXT.md)를 따른다. 새 용어가 생기거나 뜻이 바뀌면 거기에 먼저 적는다
