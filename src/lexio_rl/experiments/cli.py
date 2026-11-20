"""명령줄 사용법. 저장소 루트에서 `uv run --locked python -m lexio_rl.experiments <명령>`으로 실행한다.

보기만 하는 명령 (파일을 바꾸지 않음)
    list [--owner 이름] [--experiment 실험] [--status 상태]
        실행 목록과 각 실행의 상태, 담당자, 결과 유무, 시작 가능 여부를 보여 준다.
    status [실행 ID]
        실행 ID 없이: 상태별·담당자별 개수 요약. 실행 ID와 함께: 그 실행의 자세한 상태.

실행 목록을 바꾸는 명령 (바꾼 뒤 experiments/runs.csv를 커밋·push)
    assign <실행 ID> <이름>
        담당자를 정한다. 시작 전에 담당을 적고 커밋해서 두 사람이 같은 실행을 돌리지 않게 한다.
    set-status <실행 ID> <대기|실행중|완료>
        상태를 손으로 바꾼다 (정식 실행은 자동으로 바꾸므로 보통은 필요 없음).

실행과 합치기
    run <실행 ID> [--quick] [--fresh] [--allow-dirty] [--ignore-owner]
        실행 하나를 돌린다. 중간에 멈췄으면 같은 명령으로 이어서 돈다.
    aggregate [--out 폴더]
        results/를 모두 읽어 실행별 표와 95% 신뢰구간 표를 만든다. --out은 저장소 루트 기준.
"""

import argparse
import sys
from collections import Counter
from collections.abc import Sequence

from .aggregate import main_aggregate
from .checkpoints import CheckpointStore
from .paths import RepoPaths
from .config import validate_all_configs
from .results import is_finished, read_meta_if_any
from .run_list import (
    STATUS_DONE,
    STATUS_RUNNING,
    STATUS_WAITING,
    RunListError,
    RunSpec,
    assign,
    find_run,
    load_run_list,
    set_status,
)
from .runner import OWNER_ENV, RunRefusedError, main_run, missing_dependencies

# 띄어쓰기 없이·영어로 써도 알아듣게 한다 ("실행 중"은 따옴표가 필요해서 불편하므로).
STATUS_ALIASES = {
    "대기": STATUS_WAITING, "waiting": STATUS_WAITING,
    "실행중": STATUS_RUNNING, "실행 중": STATUS_RUNNING, "running": STATUS_RUNNING,
    "완료": STATUS_DONE, "done": STATUS_DONE,
}


def _load(paths: RepoPaths) -> list[RunSpec]:
    runs = load_run_list(paths.run_list)
    validate_all_configs((r.config for r in runs), paths.configs)
    return runs


def _has_finished_result(paths: RepoPaths, run_id: str) -> bool:
    """results/<ID>/에 완료된 결과가 있는지 (목록의 상태 칸과 별개로 결과 파일 기준)."""
    return is_finished(read_meta_if_any(paths.result_dir(run_id)))


def _list_runs(owner: str | None, experiment: str | None, status: str | None) -> int:
    paths = RepoPaths.discover()
    runs = _load(paths)
    store = CheckpointStore(paths.checkpoint_root())
    wanted_status = STATUS_ALIASES.get(status, status) if status else None
    shown = [
        run for run in runs
        if (owner is None or run.owner == owner)
        and (experiment is None or run.experiment == experiment)
        and (wanted_status is None or run.status == wanted_status)
    ]
    print(f"{'실행 ID':<36} {'상태':<6} {'결과':<6} {'담당':<8} 시작 가능")
    for run in shown:
        waiting_for = missing_dependencies(run, store)
        ready = "예" if not waiting_for else "대기: " + ",".join(waiting_for)
        result = "완료" if _has_finished_result(paths, run.run_id) else "-"
        print(f"{run.run_id:<36} {run.status:<6} {result:<6} {run.owner or '-':<8} {ready}")
    print(f"({len(shown)}/{len(runs)}개 표시)")
    return 0


def _show_status(run_id: str | None) -> int:
    paths = RepoPaths.discover()
    runs = _load(paths)
    if run_id is None:
        by_status = Counter(run.status for run in runs)
        by_owner = Counter(run.owner or "(담당 없음)" for run in runs)
        finished = sum(_has_finished_result(paths, run.run_id) for run in runs)
        print(f"전체 {len(runs)}개 실행: " + ", ".join(f"{s} {by_status.get(s, 0)}" for s in (STATUS_WAITING, STATUS_RUNNING, STATUS_DONE)))
        print(f"results/에 완료 결과가 있는 실행: {finished}개")
        print("담당자별: " + ", ".join(f"{name} {count}" for name, count in sorted(by_owner.items())))
        return 0
    run = find_run(runs, run_id)
    store = CheckpointStore(paths.checkpoint_root())
    waiting_for = missing_dependencies(run, store)
    print(f"{run.run_id}: 실험 {run.experiment}, 설정 {run.config}, 시드 {run.seed}")
    print(f"  상태 {run.status}, 담당 {run.owner or '-'}, 결과 {'완료' if _has_finished_result(paths, run.run_id) else '없음'}")
    print(f"  선행 실행: {', '.join(run.depends_on) or '없음'}" + (f" (아직 없음: {', '.join(waiting_for)})" if waiting_for else ""))
    progress = store.read_progress(run.run_id, "latest")
    if progress:
        print(f"  이 컴퓨터의 중간 체크포인트: {progress['rounds_done']}라운드")
    return 0


def _assign(run_id: str, owner: str) -> int:
    paths = RepoPaths.discover()
    _load(paths)
    updated = assign(paths.run_list, run_id, owner)
    print(f"{updated.run_id}: 담당 {updated.owner}. experiments/runs.csv를 커밋·push해 주세요.")
    print(f"정식 실행 전에 환경 변수 {OWNER_ENV}={updated.owner}를 설정해 두세요.")
    return 0


def _set_status(run_id: str, status: str) -> int:
    if status not in STATUS_ALIASES:
        print(f"[lexio-exp] 상태는 대기 / 실행중 / 완료 중 하나로 적어 주세요: {status}", file=sys.stderr)
        return 2
    paths = RepoPaths.discover()
    _load(paths)
    updated = set_status(paths.run_list, run_id, STATUS_ALIASES[status])
    print(f"{updated.run_id}: 상태 {updated.status}. experiments/runs.csv를 커밋·push해 주세요.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m lexio_rl.experiments", description="렉시오 RL 실험 실행 체계 (스펙 3)")
    commands = parser.add_subparsers(dest="command", required=True)

    listing = commands.add_parser("list", help="실행 목록과 상태를 보여 준다 (파일을 바꾸지 않음)")
    listing.add_argument("--owner", help="이 담당자의 실행만")
    listing.add_argument("--experiment", help="이 실험의 실행만")
    listing.add_argument("--status", help="이 상태의 실행만 (대기 / 실행중 / 완료)")

    status = commands.add_parser("status", help="상태 요약 또는 실행 하나의 자세한 상태 (파일을 바꾸지 않음)")
    status.add_argument("run_id", nargs="?")

    assigning = commands.add_parser("assign", help="담당자를 정한다 (실행 목록을 바꿈)")
    assigning.add_argument("run_id")
    assigning.add_argument("owner")

    setting = commands.add_parser("set-status", help="상태를 바꾼다 (실행 목록을 바꿈)")
    setting.add_argument("run_id")
    setting.add_argument("status", help="대기 / 실행중 / 완료")

    run = commands.add_parser("run", help="실행 하나를 돌린다")
    run.add_argument("run_id", help="experiments/runs.csv의 run_id")
    run.add_argument("--quick", action="store_true", help="빠른 확인 모드 (몇 분 안에 끝남, 결과는 runs/quick/)")
    run.add_argument("--fresh", action="store_true", help="이어서 돌리지 않고 처음부터 (이전 미완료 결과는 runs/로 옮겨 둠)")
    run.add_argument("--allow-dirty", action="store_true", help="커밋 안 한 변경이 있어도 정식 실행 (meta.json에 기록)")
    run.add_argument("--ignore-owner", action="store_true", help=f"담당자와 {OWNER_ENV}가 달라도 정식 실행")

    aggregate = commands.add_parser("aggregate", help="results/를 합쳐 표를 만든다")
    aggregate.add_argument("--out", help="표를 쓸 폴더 (저장소 루트 기준, 기본: runs/aggregate)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            return main_run(
                args.run_id, quick=args.quick, fresh=args.fresh,
                allow_dirty=args.allow_dirty, ignore_owner=args.ignore_owner,
            )
        if args.command == "list":
            return _list_runs(args.owner, args.experiment, args.status)
        if args.command == "status":
            return _show_status(args.run_id)
        if args.command == "assign":
            return _assign(args.run_id, args.owner)
        if args.command == "set-status":
            return _set_status(args.run_id, args.status)
        if args.command == "aggregate":
            return main_aggregate(args.out)
    except (RunRefusedError, RunListError, FileNotFoundError, KeyError, LookupError, ValueError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"[lexio-exp] {message}", file=sys.stderr)
        return 2
    return 2
