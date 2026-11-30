# 재현 안내

이 저장소와 GitHub Release에 공개한 가중치만으로 보고한 실험 결과를 다시 확인하는 방법을 정리한다. 확인 수준은 세 가지다.

| 수준 | 내용 | 가중치 | 걸리는 시간 |
| --- | --- | --- | --- |
| A. 재집계 | 저장된 결과 파일로 표와 판정을 다시 만든다 | 필요 없음 | 몇 분 |
| B. 재평가 | 공개한 최종 가중치로 공식 평가를 다시 돌려 기록과 판 단위로 비교한다 | 필요 | 모델 하나당 100분배 4~20초, 전체 10,002판 약 2분 |
| C. 재학습 | 실행 목록대로 학습부터 다시 한다 | 선행 실행 것만 | 1단계 합계 약 17시간, 2단계 합계 약 36시간 |

## 1. 무엇이 어디에 있나

- **코드와 결과**: 이 저장소의 `main`. 실행별 결과는 `results/<실행 ID>/`에 있다(`meta.json`, `curve.csv`, `eval.csv`, `eval_deals.csv.gz`). 실행 목록은 `experiments/runs.csv`, 설정은 `configs/*.toml`.
- **가중치**: GitHub Release 두 곳에 공식 결과표에 쓴 최종 체크포인트(`checkpoints/<실행 ID>/final/` 내용)를 `<실행 ID>.zip`으로 올렸다. 튜닝(screen·confirm)과 Q-15·P6 파일럿 가중치는 넣지 않았다.
  - [`ckpt-stage1`](https://github.com/sion0507/lexio-rl/releases/tag/ckpt-stage1): 1단계 본 실험 PPO·MC Q·SARSA·Q-learning × 시드 200~204(20개)
  - [`ckpt-stage2`](https://github.com/sion0507/lexio-rl/releases/tag/ckpt-stage2): 2단계 Oracle 5, B0 5, B1 3, B2 5, B3 3, B4용 완전정보 가치망 1(22개)
  - 각 Release의 `SHA256SUMS.txt`에 모든 ZIP의 해시가 있다. 내려받는 양은 합계 약 1.2GB, 풀면 약 4.3GB다.
- **#66 정보 경로 2×2**(Q2 후속 진단): `scripts/info_2x2.py`, `results/x66-info-2x2/`, `reports/2026-11-29-정보 경로 2x2.md`, 결정 D-138·D-139.
- **보완 실험**: `results/`의 `x2-*`·`X2-*` 폴더는 결과만 남긴 것이고 코드와 가중치는 공개하지 않는다. `docs/decisions.md`에 D-133~D-137이 없는 것은 이 비공개 보완 실험에 쓴 번호이기 때문이다. PR #65(승자 중심 정산)는 결과 보존용이며 이 연구의 주장에 들어가지 않는다.

## 2. 설치

[uv](https://docs.astral.sh/uv/getting-started/installation/)를 설치하고 다음을 실행한다. Python 3.13과 `uv.lock`에 고정된 의존성(torch 2.15.0 등)이 설치된다. PyTorch는 extra로만 설치되므로 `--extra`를 빼면 안 된다. NVIDIA GPU(CUDA 13.2를 지원하는 드라이버)는 `cu132`, GPU가 없거나 macOS면 `cpu`를 쓴다.

```sh
git clone https://github.com/sion0507/lexio-rl.git
cd lexio-rl
uv sync --locked --extra cu132    # 또는 --extra cpu
uv run --locked pytest            # 557 passed
```

한 번 `uv sync`한 뒤의 `uv run --locked`에는 `--extra`를 붙이지 않아도 된다(설치된 torch는 그대로 남는다). ROS 등으로 `PYTHONPATH`에 외부 패키지가 들어 있으면 pytest가 외부 플러그인을 불러오다 실패할 수 있다. 그때는 `env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --locked pytest`로 실행한다.

## 3. 가중치 받기

인증은 필요 없다. 저장소 루트에서 다음을 실행하면 ZIP을 `../lexio-weights/`에 받아 해시를 확인하고 `checkpoints/<실행 ID>/final/`에 푼다(`checkpoints/`는 git에서 제외된다).

```sh
for tag in ckpt-stage1 ckpt-stage2; do
  base=https://github.com/sion0507/lexio-rl/releases/download/$tag
  mkdir -p ../lexio-weights/$tag
  curl -fsSL -o ../lexio-weights/$tag/SHA256SUMS.txt $base/SHA256SUMS.txt
  for z in $(awk '{print $2}' ../lexio-weights/$tag/SHA256SUMS.txt); do
    curl -fsSL -o ../lexio-weights/$tag/$z $base/$z
  done
  (cd ../lexio-weights/$tag && sha256sum -c SHA256SUMS.txt)    # macOS: shasum -a 256 -c
done
for z in ../lexio-weights/*/*.zip; do
  run=$(basename "$z" .zip)
  uv run --locked python -m zipfile -e "$z" "checkpoints/$run/final"
done
```

`python -m lexio_rl.experiments`와 `scripts/replay_eval.py`는 환경 변수 `LEXIO_CHECKPOINT_DIR`로 다른 위치를 가리킬 수 있지만, `scripts/info_2x2.py`는 `checkpoints/`만 읽는다.

## 4. 수준 A: 재집계

가중치 없이 저장된 결과로 표와 판정을 다시 만든다. 아래 네 명령은 `results/` 안의 추적 파일을 덮어쓰므로, 실행 뒤 `git status`가 비어 있으면 기록과 바이트 단위로 같게 재현된 것이다.

```sh
uv run --locked python scripts/stage1_report.py              # 1단계 비교표와 기본 정책 선정 → results/spec4-main/
uv run --locked python scripts/tuning_summary.py             # 1단계 튜닝 정리 → results/spec4-tuning/
uv run --locked python results/spec7-b4/analyze.py           # B4 수읽기 판정(H3)
uv run --locked python results/x66-info-2x2/analyze.py       # #66 2×2 판정
git status --short
```

2단계 표 전체는 `uv run --locked python -m lexio_rl.experiments aggregate --out runs/agg`로 다시 만든다. 결과는 `results/spec6-b3/`의 표와 같다(`results/spec5-main/`은 B3를 넣기 전 표라서 B3 줄이 다르다).

## 5. 수준 B: 공개한 가중치로 재평가

`scripts/replay_eval.py`는 학습 없이 최종 가중치를 불러와 공식 최종 평가의 앞쪽 N개 분배(분배 0~N−1 × 좌석 3)를 다시 돌리고, 기록된 `eval_deals.csv.gz`와 판 단위로 비교한다. 평가 분배와 좌석별 난수는 분배 수와 관계없으므로 앞쪽 N개 분배의 점수는 공식 평가의 같은 판과 같아야 한다. 다른 판이 하나라도 있으면 종료 코드 1을 낸다.

```sh
uv run --locked python scripts/replay_eval.py S2-B2-s2-b2-s200                  # Smart 상대 100분배(300판)
uv run --locked python scripts/replay_eval.py S2-B2-s2-b2-s200 --deals 3334      # 공식 평가 전체 10,002판
uv run --locked python scripts/replay_eval.py S1-QL-ql-v1-main-s203 --opponent Greedy --device cpu
```

- 실행 ID는 `results/`의 폴더 이름과 같다. 결과는 `runs/replay/<실행 ID>/`(git 제외)에 쓴다.
- `meta.json`의 `depends_on`에 적힌 선행 실행의 가중치도 있어야 한다. 예를 들어 2단계 belief 학습기(Oracle s201 이후, B1~B3)는 S2-Oracle s200을, B4(`S2-B4-*`)는 B3 s200·S1-PPO s200·가치망 s200을 쓴다.
- 학습이 없는 평가 전용 실행(B4 다섯 조건, `S1-PPO-ppo-sample-main-s*`)은 선행 실행 가중치만 있으면 된다.

**#66 2×2**: 원래 결과를 다른 곳으로 옮긴 뒤 같은 셀을 짧게 돌리고, 원래 `deals.csv`의 앞쪽 분배와 비교한다. `info_2x2.py` docstring에 적힌 `summary` 명령은 없으므로, 판정 집계는 위의 `analyze.py`를 쓴다.

```sh
mv results/x66-info-2x2/S0-s200 ../x66-S0-s200-orig
uv run --locked python scripts/info_2x2.py run --cell S0 --seed 200 --deals 50 --jobs 8 --device cuda
diff <(awk -F, 'NR>1 && $1<50 {print $1,$2,$3}' ../x66-S0-s200-orig/deals.csv | sort) <(awk -F, 'NR>1 {print $1,$2,$3}' results/x66-info-2x2/S0-s200/deals.csv | sort) && echo 일치    # 분배·좌석·점수 비교(시간 열 제외)
rm -r results/x66-info-2x2/S0-s200 && mv ../x66-S0-s200-orig results/x66-info-2x2/S0-s200
```

## 6. 수준 C: 재학습

```sh
uv run --locked python -m lexio_rl.experiments run S1-MC-mcq-v4-main-s200 --quick    # 짧은 확인(runs/quick/)
```

- 선행 실행이 필요한 실행(2단계 대부분)을 `--quick`으로 돌릴 때는 선행 실행의 최종 가중치를 `runs/quick/checkpoints/<실행 ID>/final/`에도 두어야 한다.
- 정식 실행은 완료된 결과를 덮어쓰지 않는다. 다시 돌리려면 `results/<실행 ID>/`를 다른 곳으로 옮긴다. 그리고 환경 변수 `LEXIO_OWNER`를 `experiments/runs.csv`의 담당자 이름(`sion`)으로 두거나 `--ignore-owner`를 붙이고, 커밋하지 않은 변경이 없는 git 작업 폴더에서 실행한다(`--allow-dirty`로 넘기면 `meta.json`에 남는다).
- 원래 학습 시간(`meta.json` 실측): 1단계 본 실험 20개 합계 약 17시간, 2단계 합계 약 36시간(RTX 5070 Ti).
- 재학습 결과가 비트 단위로 같은지는 확인하지 않았다.

## 7. 검증 결과(2026-11-30)

공개한 것만으로 재현되는지, 원래 작업 폴더와 uv 캐시를 쓰지 않는 새 환경에서 확인했다. 저장소를 인증 없이 clone하고, 새 uv 캐시와 uv가 관리하는 Python으로 `uv sync --locked`를 했다. 가중치도 Release에서 인증 없이 받았고 42개 모두 해시가 맞았다.

| 확인 | 범위 | GPU 환경(`cu132`) | CPU 환경(`cpu`) |
| --- | --- | --- | --- |
| 테스트 | `pytest` | 557 passed | 557 passed |
| 수준 A | 위 네 스크립트 | `git status` 비어 있음(바이트 단위 일치) | — |
| 수준 A | `aggregate`의 2단계 표 6개 | `results/spec6-b3/`와 일치 | — |
| 수준 B | 공식 모델 41개 × Smart 전체 10,002판 | **모든 판 일치**(41개 합계 약 88분) | — |
| 수준 B | B0·Oracle 10개 × Smart 전체 10,002판 | 모든 판 일치 | 100,020판 중 17판(0.017%) 다름, 모델 평균 차이 최대 0.005점 |
| 수준 B | 41개 + B4 다섯 조건 + PPO 샘플링 2개 × 100분배 | 모든 판 일치 | 모델 종류 10개 × 100분배 모두 일치 |
| 수준 B | #66 2×2 네 셀 × 시드 200·204 × 50분배 | 1,200판 모두 일치 | — |
| 수준 C | MC·SARSA·QL·Oracle·B0·B1·B2·B3·가치망·PPO `--quick` | 모두 `finished` | — |

공식 모델 41개 = 1단계 네 방법 × 시드 5, Oracle 5, B0 5, B1 3, B2 5, B3 3.

## 8. 장비 차이

| 항목 | 원래 실험 | 이번 검증 |
| --- | --- | --- |
| 컴퓨터 | AMD Ryzen 7 7800X3D(8코어 16스레드), 메모리 32GB, RTX 5070 Ti 16GB | 같은 컴퓨터 |
| OS·드라이버 | Linux 7.0.0-44, NVIDIA 드라이버 595.99, CUDA 13.2 | 같음 |
| Python·라이브러리 | Python 3.13.18, torch 2.15.0+cu132, numpy 2.5.5(`uv.lock`) | 같은 버전을 새 캐시에서 다시 설치. CPU 검증은 torch 2.15.0+cpu |

- **CPU와 CUDA 차이**: 같은 가중치라도 부동소수점 계산 순서가 달라, 행동 가치가 거의 같은 상황에서 argmax가 바뀔 수 있다. CPU에서는 전체 10,002판 중 0~4판이 기록(CUDA)과 달랐다. 결론을 바꿀 크기는 아니지만, 판 단위 일치는 CUDA에서만 확인했다. #66 원래 실행에서도 CPU로 돌린 D 셀이 같은 가중치의 공식 평가(CUDA)와 30,000판 중 4판 달랐는데, 같은 현상이다.
- **확인하지 못한 범위**: 다른 GPU 모델·드라이버·OS(Windows·macOS)에서의 판 단위 일치, 재학습의 비트 단위 일치, Docker 같은 컨테이너에서의 실행.
