"""명령줄 사용법. 저장소 루트에서 `uv run python -m lexio_rl.experiments <명령>`으로 실행한다.

    run <실행 ID> [--quick] [--fresh] [--no-status-update]
        실행 하나를 돌린다. 중간에 멈췄으면 같은 명령으로 이어서 돈다.
    list
        실행 목록과 각 실행의 상태, 담당자, 시작 가능 여부를 보여 준다.
    status <실행 ID> <대기|실행중|완료> [--owner 이름]
        실행 목록의 상태와 담당자를 바꾼다 (시작 전에 담당자를 적고 커밋하는 용도).
    aggregate [--out 폴더]
        results/를 모두 읽어 실행별 표와 95% 신뢰구간 표를 만든다.
"""

import argparse
import sys
from collections.abc import Sequence

from .aggregate import main_aggregate
from .checkpoints import default_store
from .paths import RepoPaths
from .run_list import STATUS_DONE, STATUS_RUNNING, STATUS_WAITING, load_run_list, set_status
from .runner import main_run

# 띄어쓰기 없이·영어로 써도 알아듣게 한다 ("실행 중"은 따옴표가 필요해서 불편하므로).
STATUS_ALIASES = {
    "대기": STATUS_WAITING, "waiting": STATUS_WAITING,
    "실행중": STATUS_RUNNING, "실행 중": STATUS_RUNNING, "running": STATUS_RUNNING,
    "완료": STATUS_DONE, "done": STATUS_DONE,
}


def _list_runs() -> int:
    paths = RepoPaths.discover()
    runs = load_run_list(paths.run_list)
    store = default_store(paths.checkpoints)
    print(f"{'실행 ID':<28} {'상태':<6} {'담당':<8} {'시작 가능':<10} 설정")
    for run in runs:
        waiting_for = [d for d in run.depends_on if not store.has_final(d)]
        ready = "예" if not waiting_for else "대기: " + ",".join(waiting_for)
        print(f"{run.run_id:<28} {run.status:<6} {run.owner or '-':<8} {ready:<10} {run.config} (seed {run.seed})")
    return 0


def _set_status(run_id: str, status: str, owner: str | None) -> int:
    if status not in STATUS_ALIASES:
        print(f"상태는 대기 / 실행중 / 완료 중 하나로 적어 주세요: {status}", file=sys.stderr)
        return 2
    paths = RepoPaths.discover()
    updated = set_status(paths.run_list, run_id, STATUS_ALIASES[status], owner=owner)
    print(f"{updated.run_id}: 상태 {updated.status}, 담당 {updated.owner or '-'}. experiments/runs.csv를 커밋해 주세요.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m lexio_rl.experiments", description="렉시오 RL 실험 실행 체계 (스펙 3)")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="실행 하나를 돌린다")
    run.add_argument("run_id", help="experiments/runs.csv의 run_id")
    run.add_argument("--quick", action="store_true", help="빠른 확인 모드 (몇 분 안에 끝남, 결과는 runs/quick/)")
    run.add_argument("--fresh", action="store_true", help="이어서 돌리지 않고 처음부터 다시 돌린다")
    run.add_argument("--no-status-update", action="store_true", help="실행 목록의 상태를 자동으로 바꾸지 않는다")

    commands.add_parser("list", help="실행 목록과 상태를 보여 준다")

    status = commands.add_parser("status", help="실행 목록의 상태·담당자를 바꾼다")
    status.add_argument("run_id")
    status.add_argument("status", help="대기 / 실행중 / 완료")
    status.add_argument("--owner", help="담당자 이름")

    aggregate = commands.add_parser("aggregate", help="results/를 합쳐 표를 만든다")
    aggregate.add_argument("--out", help="표를 쓸 폴더 (기본: runs/aggregate)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return main_run(args.run_id, quick=args.quick, fresh=args.fresh, update_status=not args.no_status_update)
    if args.command == "list":
        return _list_runs()
    if args.command == "status":
        return _set_status(args.run_id, args.status, args.owner)
    if args.command == "aggregate":
        return main_aggregate(args.out)
    return 2
