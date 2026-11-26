# 1단계 튜닝 실행 안내 (팀원용)

1단계 튜닝 선별 실행(4방법 × 5설정 × 시드 2 = 40회, D-86)을 각자 컴퓨터에서 돌리는 순서다. 확인 실행 8회도 같은 순서(4번부터)로 돌린다.

- 명령은 모두 저장소 루트에서 PowerShell로 실행한다.
- `<실행ID>`는 `experiments/runs.csv`의 `run_id`로 바꿔 쓴다. 예: `S1-MC-mcq-v1-screen-s0`. 선별 40줄의 이름과 설정은 D-91에 있다(`S1-PPO-ppo-ent005-screen-s1`, `S1-QL-ql-v3-screen-s0` 등). 확인 실행 8줄(`S1-QL-ql-v1-confirm-s100` 등)은 D-93에 있다. 2026-11-27에 선별·확인 48회를 모두 한 컴퓨터에서 돌려 마쳤다([results/spec4-tuning/](../results/spec4-tuning/README.md)).
- `내이름`은 `runs.csv`의 담당 칸에 적을 이름이다. 모든 곳에서 글자 하나까지 같게 쓴다.
- 실행 체계 전체 규칙은 [README](../README.md)의 "실험 실행 체계"와 [05-experiments.md](spec/05-experiments.md) 8절을 따른다.

## 1. 처음 한 번만: 저장소와 설치 맞추기

main 최신 코드를 받는다.

```powershell
git switch main
```

```powershell
git pull origin main
```

설치한다. NVIDIA GPU가 있으면 `cu132`, 없으면 `cpu`.

```powershell
uv sync --locked --extra cu132
```

```powershell
uv sync --locked --extra cpu
```

GPU가 인식되는지 확인한다. GPU 설치면 `True`, CPU 설치면 `False`가 정상이다.

```powershell
uv run --locked python -c "import torch; print(torch.cuda.is_available())"
```

## 2. 내 이름을 환경 변수로 등록 (한 번만)

정식 실행은 `LEXIO_OWNER`가 `runs.csv`의 담당자와 같아야 시작한다(D-76). 등록한 뒤 **터미널을 새로 열어야** 적용된다.

```powershell
[Environment]::SetEnvironmentVariable("LEXIO_OWNER", "내이름", "User")
```

새 터미널에서 확인한다.

```powershell
$env:LEXIO_OWNER
```

## 3. 오래 돌릴 준비 (선택)

전원 연결 상태에서 절전 모드로 들어가지 않게 한다. 튜닝이 끝나면 원래 값으로 되돌린다.

```powershell
powercfg /change standby-timeout-ac 0
```

## 4. 내 담당 실행 정하기

최신 목록을 받는다.

```powershell
git pull origin main
```

아직 아무도 안 잡은 실행을 본다. 담당 칸이 `-`인 줄이 빈 실행이다.

```powershell
uv run --locked python -m lexio_rl.experiments list --status 대기
```

내가 돌릴 실행마다 담당을 적는다. 리드가 정한 분배가 있으면 그대로 따른다.

```powershell
uv run --locked python -m lexio_rl.experiments assign <실행ID> 내이름
```

담당을 적었으면 **바로** 커밋·push한다. 두 사람이 같은 실행을 잡지 않게 하기 위함이다.

```powershell
git add experiments/runs.csv
```

```powershell
git commit -m "chore: assign tuning screen runs to 내이름"
```

```powershell
git push origin main
```

push가 거절되면 먼저 받고 다시 push한다.

```powershell
git pull --rebase origin main
```

```powershell
git push origin main
```

`runs.csv`가 충돌하면 누군가 같은 줄을 먼저 잡았다는 뜻이다. 충돌 표시(`<<<<<<<`, `=======`, `>>>>>>>`)를 지우고 상대방 담당은 그대로 둔 채 내 줄만 남긴 뒤 이어서 진행한다. 이미 잡힌 실행은 다른 빈 실행으로 바꿔 다시 `assign`한다.

```powershell
git add experiments/runs.csv
```

```powershell
git rebase --continue
```

내 담당 목록을 확인한다.

```powershell
uv run --locked python -m lexio_rl.experiments list --owner 내이름
```

## 5. 빠른 확인 (몇 분)

설치와 결과 파일 형식이 맞는지 본다. 결과는 `runs/quick/`에만 남고 정식 결과에 들어가지 않는다(D-65). 여러 방법을 맡았으면 방법마다 하나씩 해 본다.

```powershell
uv run --locked python -m lexio_rl.experiments run <실행ID> --quick
```

## 6. 정식 실행

```powershell
uv run --locked python -m lexio_rl.experiments run <실행ID>
```

- 시작하면 `runs.csv`의 상태가 자동으로 `실행중`이 된다. 이 변경은 따로 커밋하지 않아도 된다.
- 커밋 안 한 코드·설정 변경이 있으면 시작하지 않는다. `--allow-dirty`, `--ignore-owner`는 쓰지 않는다(쓰면 meta.json에 남음).
- **중간에 멈추면**(Ctrl+C, 재부팅 등) 위와 **같은 명령**을 다시 실행한다. 마지막 중간 체크포인트부터 이어서 돈다(D-77). `--fresh`는 쓰지 않는다.
- 실행 중에는 `git pull`을 하지 않고 저장소 파일도 고치지 않는다.
- 한 컴퓨터에서는 실행을 하나씩 차례로 돌린다(동시 실행은 확인하지 않았음).

다른 터미널에서 진행 상황을 본다.

```powershell
uv run --locked python -m lexio_rl.experiments status <실행ID>
```

## 7. 끝나면 결과 올리기

화면에 `완료. 결과: results/...`가 나오면 `results/<실행ID>/`와 `experiments/runs.csv`가 바뀌었는지 확인한다.

```powershell
git status
```

```powershell
git add results/<실행ID> experiments/runs.csv
```

```powershell
git commit -m "chore: add tuning screen result <실행ID>"
```

```powershell
git pull --rebase origin main
```

`runs.csv`가 충돌하면 4절과 같은 방법으로 해결한다. 양쪽 줄의 상태 변경이 모두 남게 한다.

```powershell
git push origin main
```

- 선별 실행의 체크포인트(`checkpoints/`)는 다른 실행의 선행 조건이 아니므로 올리지 않는다(D-81).
- `runs/` 아래 상세 로그도 git에 올리지 않는다.

## 8. 다음 실행

다음 실행을 시작하기 전에 최신 main을 받고 6절로 돌아간다.

```powershell
git pull origin main
```

전체 진행 상황(상태별·담당자별 개수)을 본다.

```powershell
uv run --locked python -m lexio_rl.experiments status
```

## 주의

- 튜닝이 도는 동안 main의 학습 코드와 설정 파일은 바꾸지 않는다. 바뀌면 같은 튜닝 안에서 실행마다 코드가 달라진다. 각 실행의 commit은 `meta.json`에 남는다.
- `experiments/runs.csv`는 UTF-8(BOM) 파일이다. Excel로 열어 저장하지 말고 텍스트 편집기를 쓴다.
- 담당을 넘겨받을 때는 `assign`으로 담당자를 바꾸고 커밋·push한 뒤 돌린다.
