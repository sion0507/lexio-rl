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

저장소 루트에서 다음 명령을 실행한다. uv가 Python 3.13과 잠금 파일에 기록된 의존성을 준비하고 `lexio_rl` 패키지를 설치한다 ([D-53·D-56](docs/decisions.md)).

```sh
uv sync --locked
uv run --locked pytest
```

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

## Greedy·Smart와 Smart 동결 (스펙 2-2·2-3)

`lexio_rl.agents.GreedyAgent`와 `SmartAgent`도 같은 하네스에 생성 함수로 넘긴다. Greedy는 선이면 가장 낮은 싱글, 선이 아니면 가장 낮은 합법 조합을 내고 낼 조합이 없을 때만 패스한다. Smart는 관측의 손패를 기존 규칙 엔진으로 5장 조합 → 트리플 → 페어 → 싱글 순서로 분해하고, 분해한 조합만 사용한다. 5장 조합은 종류가 높은 것부터, 같은 종류는 낮은 서열부터 뽑는다. 서열 동점은 타일 ID 튜플 오름차순으로 정한다. 패를 모두 털 수 있는 행동은 모든 다른 조건보다 우선한다.

Smart는 선이면 1·2가 없는 가장 큰 분해 조합 중 가장 낮은 것을 낸다. 모든 조합에 1·2가 있으면 D-60의 장수·서열·타일 순으로 가장 낮은 것을 낸다. 선이 아니면 바닥을 이기는 가장 낮은 분해 조합을 쓰되, 1·2가 있는 조합은 상대 남은 장수 또는 내 남은 장수 임계값을 만족해야 한다. 임계값은 `SmartAgent(opponent_threshold=3, own_threshold=4)`처럼 지정한다. 빈 상대 슬롯은 임계값 판단에서 제외한다.

동결 검증은 다음 명령으로 별도로 실행한다. 전체 분배를 사용하는 작업이며 실행 체계(스펙 3)와는 독립적이다.

```sh
uv run --locked python -m lexio_rl.freeze_smart --output-dir results/spec2-smart-freeze
```

Random 대 Random, Greedy 대 Random을 먼저 평가한 뒤 Smart 후보마다 Smart 대 Random과 두 방향의 Smart·Greedy 교차 대전을 기록한다. 상대별로 3,334분배 × 3자리 = 10,002라운드다. 기본 점검을 통과하지 못하면 즉시 멈춘다. Smart 대 Greedy의 분배별 회전 평균에서 구한 95% 신뢰구간 하한이 양수이면 통과한다. 초기값 `(3, 4)`가 실패하면 이슈 #11의 후보를 상대 임계값 우선 오름차순으로 시도한다. 중복인 초기값은 다시 평가하지 않는다. 모든 후보가 실패하면 동결하지 않고 실패 결과를 남긴다.

각 상대 구성의 CSV, `validation.json`(시도한 임계값·평균·신뢰구간), `smart_trace.json`(고정 분배의 회귀 검사용 행동 기록)을 출력한다. `--num-deals`는 개발용 확인에만 쓸 수 있으며 3,334분배가 아니면 보고서의 `frozen`은 항상 거짓이다. 검증은 GitHub Actions의 `Smart freeze evaluation`에서도 실행할 수 있다. 동결 이후 행동을 바꾸려면 새 결정을 기록하고 영향받는 평가를 다시 실행한다(D-44).

원본 D-44 Smart는 전체 평가의 기본 점검에서 미통과하여 **동결되지 않았다**. 과거 CSV·수치·중단 사유는 [원본 평가 결과](results/spec2-smart-freeze/README.md)에 보존한다. 이후 사용자 요청으로 실험한 개선안 `SmartD-v1`은 개발 분배에서 선택한 뒤 공식·별도 확인 일정에서 성능 기준을 통과했다. [한국어 개선 실험 보고서](results/spec2-smart-improvement/README.md)와 [권고 규칙](results/spec2-smart-improvement/recommended-rules.md)을 참고한다. 기존 `SmartAgent`는 그대로이며, 개선안 채택·동결은 승인 대기라 Q-11을 유지한다.

실험 정책은 `lexio_rl.smart_candidates.ExperimentalSmartAgent("A"/"B"/"C"/"D")`, 원본 비교 이름은 `OriginalSmartAgent()`다. 개발·확인 일정은 `lexio_rl.evaluation.DEVELOPMENT_SCHEDULE`, `CONFIRMATION_SCHEDULE`를 `evaluate(..., schedule=...)`에 명시적으로 넘긴다. 생략하면 공식 평가가 그대로 실행된다. 선택 절차와 실험 재현 경계는 [실험 계획](docs/smart-improvement-protocol.md), 실행 commit·시드·원본 CSV·테스트는 [결과 폴더](results/spec2-smart-improvement/)에 있다. 공식 최종 평가는 선택 후 한 번 수행했으며 점수를 보고 재튜닝하지 않았다.

### 실험 실행 체계 (스펙 3)

실행 하나는 `experiments/runs.csv`의 한 줄(실험 × 설정 × 시드)이고, 하이퍼파라미터는 `configs/<설정>.toml`에서 읽는다. 저장소 루트에서 다음 명령을 쓴다.

```sh
uv run --locked python -m lexio_rl.experiments list                       # 실행 목록과 시작 가능 여부
uv run --locked python -m lexio_rl.experiments status FAKE-smoke-s0 실행중 --owner 이름   # 담당 표시 후 커밋
uv run --locked python -m lexio_rl.experiments run FAKE-smoke-s0 --quick  # 빠른 확인 모드 (결과는 runs/quick/)
uv run --locked python -m lexio_rl.experiments run FAKE-smoke-s0          # 본 실행 (결과는 results/FAKE-smoke-s0/)
uv run --locked python -m lexio_rl.experiments aggregate                  # results/ 전체를 표와 95% 신뢰구간으로
```

- 본 실행은 `results/<실행 ID>/`에 `meta.json`, `curve.csv`, `eval.csv`, `eval_deals.csv.gz`를 남기고 실행 목록의 상태를 `완료`로 바꾼다. 결과 폴더와 `experiments/runs.csv`를 커밋·push하면 된다.
- 중간에 멈추면 같은 명령으로 다시 실행해 마지막 중간 체크포인트부터 이어서 돈다. 처음부터 다시 하려면 `--fresh`.
- 선행 실행(`depends_on`)의 최종 체크포인트가 없으면 무엇이 먼저 필요한지 알려 주고 학습 전에 멈춘다.
- 체크포인트는 기본으로 `checkpoints/`(git 제외)에 쓴다. 환경 변수 `LEXIO_CHECKPOINT_DIR`로 공유 폴더를 가리킬 수 있다 (공유 방법은 Q-16).
- 평가는 스펙 2의 평가 하네스(`lexio_rl.evaluation`)를 부른다. 하네스가 없으면 본 실행은 시작하지 않고, 빠른 확인 모드만 가짜 평가기로 파일 형식을 확인한다.
- 새 학습 방법은 `lexio_rl.experiments.interfaces.Trainer`를 구현해 `registry.py`의 `TRAINERS`에 등록하고 설정 파일의 `trainer`에 그 이름을 쓴다. 예시는 `fake.py`의 `FakeTrainer`.

## 문서 작성 규칙

- 결정이 생기면 `docs/decisions.md`에 번호(D-xx)를 붙여 기록하고, 관련 스펙 문서에서 그 번호를 참조한다
- 아직 정하지 않은 것은 `docs/decisions.md`의 미결정 사항(Q-xx)에 적고, 스펙에는 `확인 필요 (Q-xx)`로 표시한다
- 바뀐 결정은 지우지 않고 상태를 `변경됨`으로 바꾼 뒤 새 번호로 다시 적는다
- 용어는 [CONTEXT.md](CONTEXT.md)를 따른다. 새 용어가 생기거나 뜻이 바뀌면 거기에 먼저 적는다
