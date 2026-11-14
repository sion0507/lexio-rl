# Lexio RL

비대칭 정보 게임에서의 강화학습: 렉시오를 중심으로.
상대 패 추정(Belief) 모듈이 가치 기반(DMC)·정책 기반(PPO) 학습에 언제, 왜 도움이 되는지 분석한다.

## 문서

| 문서 | 내용 |
| --- | --- |
| [docs/proposal.md](docs/proposal.md) | 연구 계획서 원문 |
| [docs/decisions.md](docs/decisions.md) | 확정·잠정 결정과 미결정 사항 |
| [docs/spec/01-game-rules.md](docs/spec/01-game-rules.md) | 렉시오 규칙 (규칙 엔진 기준) |
| [docs/spec/02-environment.md](docs/spec/02-environment.md) | 학습 환경: 에피소드, 관측, 행동, 보상 |
| [docs/spec/03-belief.md](docs/spec/03-belief.md) | 상대 패 추정 모듈 (N / C / G / O) |
| [docs/spec/04-training.md](docs/spec/04-training.md) | DMC(MC·TD·n-step), PPO |
| [docs/spec/05-experiments.md](docs/spec/05-experiments.md) | 실험 조합, 가설, 지표, 분석 |

## 문서 작성 규칙

- 결정이 생기면 `docs/decisions.md`에 번호(D-xx)를 붙여 기록하고, 관련 스펙 문서에서 그 번호를 참조한다
- 아직 정하지 않은 것은 `docs/decisions.md`의 미결정 사항(Q-xx)에 적고, 스펙에는 `확인 필요 (Q-xx)`로 표시한다
- 바뀐 결정은 지우지 않고 상태를 `변경됨`으로 바꾼 뒤 새 번호로 다시 적는다
