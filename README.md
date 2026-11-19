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
