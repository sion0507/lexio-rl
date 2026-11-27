"""진입점: 실행 ID 하나로 학습·평가 전체를 돌린다 (05-experiments.md 8절 흐름 3·4번).

    python -m lexio_rl.experiments run <실행 ID>           # 정식 실행 → results/<실행 ID>/
    python -m lexio_rl.experiments run <실행 ID> --quick   # 빠른 확인 모드 → runs/quick/<실행 ID>/

한 실행이 하는 일 (순서대로)
 1. 실행 목록과 목록이 가리키는 설정 파일을 모두 검사하고, 이 실행의 설정을 읽는다
 2. 선행 실행의 최종 체크포인트가 있는지 확인한다. 없으면 무엇이 먼저 필요한지 알려 주고 멈춘다
 3. 정식 실행이면 안전 검사 (D-76): 담당자가 나인지, 커밋 안 한 코드·설정 파일 변경이 없는지,
    이미 완료된 결과를 덮어쓰지 않는지
 4. 담당자·커밋 검사를 통과한 뒤에야 저장 도중 꺼진 체크포인트의 바꿔치기를 마저 끝낸다 (D-77).
    이 복구는 완성된 체크포인트를 제자리로 돌려놓기만 하고, 그 뒤의 완료·이어서 돌리기 판정이 이 상태를 본다.
    그래서 담당자·커밋 검사에서 거부된 실행은 파일을 바꾸지 않지만, 그 뒤 단계의 거부(완료 결과에 --fresh 등)는
    복구를 마친 상태에서 멈춘다
 5. 장치(GPU/CPU)를 고르고 시드를 고정한다
 6. 중간 체크포인트가 있으면 거기서부터 이어서 돌린다
 7. `eval_interval` 라운드마다: 학습 → 학습 곡선용 평가 → curve.csv → 중간 체크포인트 → meta.json
 8. 최종 평가(eval.csv, eval_deals.csv.gz) → 최종 체크포인트 → meta.json 완료 기록 → 실행 목록 `완료`
    학습기가 최종 평가 훅(`final_evaluation_hook`, 스펙 5)을 주면 같은 최종 평가의 결정을 관찰기로 넘기고,
    평가가 끝난 뒤 훅이 2단계 결과 파일(phase.csv 등)을 결과 폴더에 쓴다

빠른 확인 모드(--quick, D-65)
- 설정 파일의 [quick] 값으로 아주 작게 돌린다 (몇 분 안에 결과 파일까지)
- 결과·로그·체크포인트를 git에 안 올라가는 runs/quick/ 아래에 둔다. 실행 목록 상태를 바꾸지 않는다
- 담당자·커밋 검사를 하지 않는다 (새 컴퓨터에서 설치 확인용)
- 빠른 확인 모드에서 스펙 2 하네스를 불러올 수 없으면 가짜 평가기를 쓴다 (숫자는 가짜, 파일 형식 확인용)
"""

import os
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .checkpoints import CheckpointStore
from .config import ExperimentConfig, load_config, validate_all_configs
from .environment_info import (
    committed_file,
    device_description,
    git_state,
    package_versions,
    seed_everything,
    select_device,
    system_info,
)
from .evaluation_adapter import HarnessEvaluator, harness_available
from .fake import FakeEvaluator
from .interfaces import Evaluator, FinalEvaluationHook, Trainer, TrainingContext
from .paths import RUN_LIST_PATH, RepoPaths
from .recorder import CsvRecorder
from .registry import get_trainer_factory
from .results import (
    EVALUATOR_FAKE,
    EVALUATOR_HARNESS,
    META_FINISHED,
    META_INTERRUPTED,
    META_RUNNING,
    CurvePoint,
    is_finished,
    missing_result_files,
    now_iso,
    read_curve,
    read_meta_if_any,
    write_curve,
    write_meta,
)
from .run_list import (
    STATUS_DONE,
    STATUS_RUNNING,
    RunListError,
    RunSpec,
    find_run,
    load_run_list,
    parse_run_list,
    set_status,
)
from .stage2_runs import check_b0_probe_runs

# 정식 실행에서 "내가 이 실행의 담당자인지" 확인할 때 쓰는 환경 변수 (D-76).
OWNER_ENV = "LEXIO_OWNER"


class RunRefusedError(RuntimeError):
    """안전 검사에 걸려 실행을 시작하지 않을 때 내는 오류. 메시지에 해결 방법을 적는다."""


class DependencyMissingError(RunRefusedError):
    """선행 실행의 최종 체크포인트가 없어서 시작할 수 없을 때 내는 오류."""


@dataclass(frozen=True)
class RunOutcome:
    run_id: str
    result_dir: Path
    rounds_done: int
    already_finished: bool = False


def _say(message: str) -> None:
    """진행 상황 출력. 줄 단위로 바로 보이게 flush한다."""
    print(f"[lexio-exp] {message}", flush=True)


def load_checked_run_list(paths: RepoPaths) -> list[RunSpec]:
    """실행 목록을 읽고, 목록이 가리키는 설정 파일까지 모두 검사한다. 목록을 읽는 모든 명령이 이 함수를 쓴다."""
    runs = load_run_list(paths.run_list)
    validate_all_configs((r.config for r in runs), paths.configs)
    check_b0_probe_runs(runs, paths.configs)
    return runs


def missing_dependencies(run: RunSpec, store: CheckpointStore) -> list[str]:
    """선행 실행 중 최종 체크포인트가 아직 없는 것. `list` 표시와 실행 판정이 같은 함수를 쓴다."""
    return [dependency for dependency in run.depends_on if not store.has_final(dependency)]


def check_dependencies(run: RunSpec, runs: Sequence[RunSpec], store: CheckpointStore) -> dict[str, Path]:
    """선행 실행이 모두 끝났는지 확인하고, 그 최종 체크포인트 폴더들을 돌려준다."""
    missing = missing_dependencies(run, store)
    if missing:
        lines = []
        for dependency in missing:
            other = find_run(runs, dependency)
            lines.append(f"  - {dependency} (상태: {other.status}, 담당: {other.owner or '담당자 없음'})")
        raise DependencyMissingError(
            f"{run.run_id}를 시작하려면 아래 실행의 최종 체크포인트가 먼저 필요합니다.\n"
            + "\n".join(lines)
            + f"\n체크포인트를 찾은 위치: {store.describe()}"
            + "\n다른 팀원이 돌렸다면 체크포인트를 받아 그 위치에 넣어 주세요 (공유 방법은 Q-16)."
        )
    return {dependency: store.final_dir(dependency) for dependency in run.depends_on}


def check_owner(run: RunSpec, *, ignore_owner: bool) -> str:
    """정식 실행을 돌리는 사람이 실행 목록의 담당자와 같은지 확인한다 (D-76)."""
    me = os.environ.get(OWNER_ENV, "").strip()
    if not run.owner:
        raise RunRefusedError(
            f"{run.run_id}에 담당자가 없습니다. 먼저 `assign {run.run_id} <이름>`으로 담당을 적고 커밋·push하세요."
        )
    if not me:
        raise RunRefusedError(f"환경 변수 {OWNER_ENV}에 내 이름을 넣어 주세요 (실행 목록의 owner와 같은 이름).")
    if me != run.owner and not ignore_owner:
        raise RunRefusedError(
            f"{run.run_id}의 담당자는 {run.owner}인데 지금 실행하는 사람은 {me}입니다. "
            "담당을 넘겨받았다면 `assign`으로 바꾸고 커밋하세요. 정말 대신 돌리려면 --ignore-owner."
        )
    return me


def run_row_is_committed(run: RunSpec, root: Path) -> bool:
    """실행 목록에서 이 실행의 줄(담당·설정·시드·선행 실행)이 마지막 커밋과 같은지.

    실행 목록 파일은 실행기가 상태 칸을 직접 바꾸므로 커밋 안 한 변경 검사에서 통째로 빠진다.
    그래서 담당자를 커밋하지 않고 바꿔 담당자 확인을 넘어가는 일을 여기서 막는다 (D-76).
    상태·메모 칸은 비교하지 않는다.
    """
    text = committed_file(root, RUN_LIST_PATH)
    if text is None:
        return False
    try:
        committed = next((r for r in parse_run_list(text) if r.run_id == run.run_id), None)
    except RunListError:
        return False
    return committed is not None and replace(committed, status="", note="") == replace(run, status="", note="")


def check_clean(git: dict[str, Any], *, allow_dirty: bool) -> None:
    """커밋 안 한 코드·설정 파일 변경이 있으면 정식 실행을 막는다. 결과를 어떤 코드로 만들었는지 commit만 보고 알 수 있게 하기 위함 (D-76)."""
    dirty = git["dirty_paths"]
    if dirty is None:
        if not allow_dirty:
            raise RunRefusedError("git 상태를 확인할 수 없습니다 (git이 없거나 저장소가 아님). 확인 없이 돌리려면 --allow-dirty.")
        return
    if dirty and not allow_dirty:
        shown = ", ".join(dirty[:5]) + (" ..." if len(dirty) > 5 else "")
        raise RunRefusedError(
            f"커밋 안 한 변경이 있어 정식 실행을 시작하지 않습니다: {shown}\n"
            "변경을 커밋한 뒤 실행하세요. 정말 이대로 돌리려면 --allow-dirty (meta.json에 기록됨)."
        )


def choose_evaluator(config: ExperimentConfig) -> tuple[Evaluator, str]:
    """평가기를 고른다. 학습을 시작하기 '전에' 골라서, 몇 시간 학습한 뒤에야
    평가기가 없다는 걸 알게 되는 일을 막는다. 가짜 평가기는 빠른 확인 모드에서만 나온다 (D-65)."""
    if harness_available():
        return HarnessEvaluator(), EVALUATOR_HARNESS
    if config.quick:
        _say("주의: 스펙 2 평가 하네스가 없어 가짜 평가기를 씁니다. 점수는 가짜이고 파일 형식 확인용입니다.")
        return FakeEvaluator(), EVALUATOR_FAKE
    raise RunRefusedError(
        "스펙 2의 평가 하네스(lexio_rl.evaluation)가 없어 정식 실행을 시작할 수 없습니다. "
        "main을 받아 설치(uv sync)를 확인하거나 --quick으로 확인만 하세요."
    )


def _evaluate_for_curve(
    trainer: Trainer, evaluator: Evaluator, config: ExperimentConfig, rounds: int, scratch: Path
) -> list[CurvePoint]:
    """학습 곡선용 평가. 분배 수를 적게(curve_deals) 써서 빨리 끝낸다.
    이때 생기는 eval 파일은 git에 안 올리는 상세 로그 폴더에 둔다."""
    summaries = evaluator.evaluate(
        trainer.agent_factory(), config.evaluation.opponents, scratch / f"curve_eval_{rounds}",
        num_players=config.num_players, num_deals=config.evaluation.curve_deals,
    )
    # belief 수준(스펙 5)은 학습기에 belief_accuracy()를 두면 curve.csv에 함께 기록된다.
    belief_accuracy: Callable[[], float] | None = getattr(trainer, "belief_accuracy", None)
    accuracy = belief_accuracy() if callable(belief_accuracy) else None
    return [
        CurvePoint(rounds, s.opponent, s.rounds, s.mean_score, s.score_std, s.win_rate, accuracy)
        for s in summaries
    ]


def _set_aside(directory: Path, backup_root: Path) -> Path | None:
    """폴더를 지우지 않고 git 밖(runs/)의 백업 위치로 옮긴다. 실수로 --fresh를 써도 되살릴 수 있게."""
    if not directory.exists():
        return None
    target = backup_root / f"replaced-{time.strftime('%Y%m%d-%H%M%S')}"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(directory), str(target))
    return target


@dataclass
class _Session:
    """실행 하나 동안 함께 다니는 값들."""

    paths: RepoPaths
    run: RunSpec
    config: ExperimentConfig
    store: CheckpointStore
    result_dir: Path
    log_dir: Path
    evaluator: Evaluator
    meta: dict[str, Any]

    @property
    def official(self) -> bool:
        return not self.config.quick

    def make_trainer(self, recorder: Any, dependency_checkpoints: dict[str, Path]) -> Trainer:
        context = TrainingContext(
            run_id=self.run.run_id, seed=self.run.seed, num_players=self.config.num_players,
            device=self.meta["device_name"], options=self.config.trainer_options, recorder=recorder,
            log_dir=self.log_dir, dependency_checkpoints=dependency_checkpoints,
            total_rounds=self.config.total_rounds,
        )
        return get_trainer_factory(self.config.trainer)(context)

    def final_evaluation(self, trainer: Trainer) -> None:
        _say(f"{self.run.run_id}: 최종 평가 (평가 분배 {self.config.evaluation.final_deals}개 × 좌석 {self.config.num_players})")
        hook = final_evaluation_hook(trainer)
        self.evaluator.evaluate(
            trainer.agent_factory(), self.config.evaluation.opponents, self.result_dir,
            num_players=self.config.num_players, num_deals=self.config.evaluation.final_deals,
            **({} if hook is None else {"observer": hook.observe}),
        )
        if hook is not None:
            hook.write(self.result_dir)

    def finish(self, rounds_done: int, train_seconds: float) -> RunOutcome:
        self.meta.update(
            status=META_FINISHED, finished_at=now_iso(), rounds_done=rounds_done,
            total_train_seconds=round(train_seconds, 3),
        )
        write_meta(self.result_dir, self.meta)
        if self.official:
            set_status(self.paths.run_list, self.run.run_id, STATUS_DONE)
        where = self.result_dir.relative_to(self.paths.root) if self.result_dir.is_relative_to(self.paths.root) else self.result_dir
        _say(f"{self.run.run_id}: 완료. 결과: {where}")
        if self.official:
            _say(f"결과 폴더와 {RUN_LIST_PATH}를 커밋·push하면 팀원이 합칠 수 있습니다.")
        return RunOutcome(self.run.run_id, self.result_dir, rounds_done)


def final_result_files(config: ExperimentConfig) -> tuple[str, ...]:
    """최종 평가 훅이 쓰는 파일 이름. 학습기(클래스)의 `final_result_files(옵션)`이 없으면 없음."""
    names = getattr(get_trainer_factory(config.trainer), "final_result_files", None)
    return tuple(names(config.trainer_options)) if callable(names) else ()


def final_evaluation_hook(trainer: Trainer) -> FinalEvaluationHook | None:
    """학습기가 주는 최종 평가 훅. 1단계 학습기처럼 없으면 None이고 최종 평가는 예전과 같다."""
    make_hook = getattr(trainer, "final_evaluation_hook", None)
    return make_hook() if callable(make_hook) else None


def run_experiment(
    run_id: str,
    *,
    quick: bool = False,
    fresh: bool = False,
    allow_dirty: bool = False,
    ignore_owner: bool = False,
    paths: RepoPaths | None = None,
) -> RunOutcome:
    """실행 하나를 끝까지 돌린다. 명령줄 `run`이 이 함수를 부른다."""
    paths = paths or RepoPaths.discover()

    # 1. 실행 목록·설정 파일 검사
    runs = load_checked_run_list(paths)
    run = find_run(runs, run_id)
    config = load_config(paths.configs, run.config, quick=quick)
    official = not quick

    store = CheckpointStore(paths.checkpoint_root(quick=quick))
    result_dir = paths.result_dir(run_id, quick=quick)
    log_dir = paths.log_dir(run_id, quick=quick)

    # 2. 선행 실행
    dependency_checkpoints = check_dependencies(run, runs, store)

    # 3. 정식 실행 안전 검사
    git = git_state(paths.root)
    owner_running = ""
    if official:
        owner_running = check_owner(run, ignore_owner=ignore_owner)
        if git["dirty_paths"] is not None and not run_row_is_committed(run, paths.root):
            git["dirty_paths"].append(f"{RUN_LIST_PATH} ({run_id} 줄)")
        check_clean(git, allow_dirty=allow_dirty)

    # 4. 담당자·커밋 검사를 통과했으니 저장 도중 꺼진 체크포인트를 복구한다.
    #    아래의 완료 판정(has_final)이 `final.old`로만 남은 체크포인트를 놓치지 않도록 판정보다 먼저 한다.
    #    선행 실행의 최종 체크포인트가 `final.old`로만 남아 있어도 선행 판정(read_progress)은 통과하므로,
    #    학습기에 넘길 `final/` 폴더가 실제로 있도록 그것도 함께 되돌려 놓는다.
    for target in (run_id, *run.depends_on):
        for note in store.recover(target):
            _say(f"{target}: {note}")

    previous_meta = read_meta_if_any(result_dir)
    previously_finished = is_finished(previous_meta)

    if fresh:
        if official and previously_finished:
            raise RunRefusedError(
                f"results/{run_id}는 이미 완료된 정식 결과라 --fresh로도 지우지 않습니다. "
                "정말 다시 돌리려면 그 폴더를 직접 옮기거나 지운 뒤(커밋 기록은 남음) 실행하세요."
            )
        backup = _set_aside(result_dir, paths.replaced_dir(run_id, quick=quick))
        store.discard(run_id)
        if backup:
            _say(f"{run_id}: 이전 결과를 {backup}로 옮겨 두고 처음부터 시작합니다.")
        previous_meta, previously_finished = None, False
    elif previously_finished and store.has_final(run_id):
        _say(f"{run_id}는 이미 끝났습니다. 다시 돌리려면 --fresh (완료된 정식 결과는 직접 옮겨야 함).")
        if official and run.status != STATUS_DONE:
            set_status(paths.run_list, run_id, STATUS_DONE)   # 완료 기록 직후 꺼져 목록만 '실행 중'으로 남은 경우
        return RunOutcome(run_id, result_dir, int(previous_meta.get("rounds_done", 0)), already_finished=True)
    elif previously_finished:
        raise RunRefusedError(
            f"results/{run_id}에 완료된 결과가 있지만 이 컴퓨터에 최종 체크포인트가 없습니다 "
            "(다른 컴퓨터에서 돌린 결과일 수 있음). 덮어쓰지 않습니다."
        )

    latest = None if fresh else store.read_progress(run_id, "latest")
    if previous_meta and not latest and not store.has_final(run_id) and previous_meta.get("rounds_done", 0) > 0:
        raise RunRefusedError(
            f"{result_dir}에 {previous_meta.get('rounds_done')}라운드까지의 기록이 있는데 이어서 돌릴 체크포인트가 없습니다. "
            "다른 컴퓨터의 기록이거나 체크포인트를 잃은 것일 수 있습니다. 처음부터 다시 하려면 --fresh."
        )

    evaluator, evaluator_name = choose_evaluator(config)

    # 5. 장치와 시드
    device = select_device()
    seed_everything(run.seed)

    meta: dict[str, Any] = {
        "run_id": run_id,
        "experiment": run.experiment,
        "config_name": run.config,
        "config": config.to_dict(),
        "seed": run.seed,
        "owner": run.owner,
        "run_by": owner_running or None,
        "depends_on": list(run.depends_on),
        "git": git,
        "allow_dirty": allow_dirty,
        "ignore_owner": ignore_owner,
        "device_name": device,
        "device": device_description(device),
        **system_info(),
        "packages": package_versions(),
        "evaluator": evaluator_name,
        "checkpoint_location": store.describe(),
        "started_at": now_iso(),
        "finished_at": None,
        "total_train_seconds": 0.0,
        "rounds_done": 0,
        "resumed": [],
        "status": META_RUNNING,
    }
    session = _Session(paths, run, config, store, result_dir, log_dir, evaluator, meta)

    # 최종 체크포인트까지 저장했는데 완료 기록 전에 꺼진 경우: 남은 마무리만 한다 (D-77).
    final = store.read_progress(run_id, "final")
    if final and not fresh:
        return _complete_from_final(session, previous_meta or {}, final, dependency_checkpoints)

    # 6. 이어서 돌리기
    rounds_done = int(latest["rounds_done"]) if latest else 0
    train_seconds = float(latest["train_seconds"]) if latest else 0.0
    if latest and previous_meta:
        meta["started_at"] = previous_meta.get("started_at", meta["started_at"])
        meta["resumed"] = [*previous_meta.get("resumed", []), {"rounds": rounds_done, "at": now_iso()}]

    recorder = CsvRecorder(log_dir, truncate_after=rounds_done)
    trainer = session.make_trainer(recorder, dependency_checkpoints)
    if latest:
        trainer.load(store.latest_dir(run_id))
        _say(f"{run_id}: 중간 체크포인트에서 이어서 돌립니다 ({rounds_done}/{config.total_rounds} 라운드)")
    # 체크포인트 이후의 학습 곡선 점은 다시 학습하면서 새로 만들어지므로 버린다.
    curve = [point for point in read_curve(result_dir) if point.rounds <= rounds_done] if latest else []
    meta.update(rounds_done=rounds_done, total_train_seconds=round(train_seconds, 3))
    write_meta(result_dir, meta)
    if official:
        set_status(paths.run_list, run_id, STATUS_RUNNING)

    try:
        # 학습 전 상태(0라운드)도 학습 곡선의 첫 점으로 남긴다.
        if rounds_done == 0:
            curve = _evaluate_for_curve(trainer, evaluator, config, 0, log_dir)
            write_curve(result_dir, curve)

        # 7. 학습 → 평가 → 저장 반복
        while rounds_done < config.total_rounds:
            chunk = min(config.eval_interval, config.total_rounds - rounds_done)
            started = time.perf_counter()
            stats = trainer.train(chunk)
            train_seconds += time.perf_counter() - started
            rounds_done += chunk
            recorder.log(rounds_done, stats)

            curve.extend(_evaluate_for_curve(trainer, evaluator, config, rounds_done, log_dir))
            write_curve(result_dir, curve)
            # curve.csv를 쓴 '뒤'에 저장해야 이어서 돌릴 때 곡선과 체크포인트가 맞는다.
            store.save(run_id, "latest", trainer.save, {"rounds_done": rounds_done, "train_seconds": train_seconds})
            meta.update(rounds_done=rounds_done, total_train_seconds=round(train_seconds, 3))
            write_meta(result_dir, meta)
            _say(f"{run_id}: {rounds_done}/{config.total_rounds} 라운드 학습, 학습 시간 {train_seconds:.1f}초")

        # 8. 최종 평가 → 최종 체크포인트 → 완료 기록
        session.final_evaluation(trainer)
        store.save(run_id, "final", trainer.save, {"rounds_done": rounds_done, "train_seconds": train_seconds})
    except BaseException:
        # Ctrl+C나 오류로 멈춰도 마지막 중간 체크포인트는 남아 있다. 같은 명령으로 다시 실행하면 이어서 돈다.
        meta.update(status=META_INTERRUPTED, total_train_seconds=round(train_seconds, 3))
        write_meta(result_dir, meta)
        _say(f"{run_id}: 중단됨. 같은 명령을 다시 실행하면 마지막 중간 체크포인트부터 이어서 돌립니다.")
        raise
    finally:
        recorder.close()

    return session.finish(rounds_done, train_seconds)


def _complete_from_final(
    session: _Session, previous_meta: dict[str, Any], final: dict[str, Any], dependency_checkpoints: dict[str, Path]
) -> RunOutcome:
    """최종 체크포인트는 있는데 완료 기록이 없을 때: 빠진 최종 평가 파일을 채우고 완료로 기록한다."""
    run_id = session.run.run_id
    _say(f"{run_id}: 최종 체크포인트는 있지만 완료 기록이 없어 마무리만 합니다.")
    if not (session.result_dir / "curve.csv").is_file():
        # curve.csv는 최종 체크포인트보다 먼저 쓰인다. 없으면 누가 지운 것이라 빈 곡선으로 채우지 않는다 (D-78).
        raise RunRefusedError(
            f"{run_id}: 최종 체크포인트는 있지만 학습 곡선(curve.csv)이 없어 마무리할 수 없습니다. "
            "결과 폴더를 되살리거나 --fresh로 처음부터 다시 돌리세요."
        )
    meta = session.meta
    meta["started_at"] = previous_meta.get("started_at", meta["started_at"])
    meta["resumed"] = [*previous_meta.get("resumed", []), {"rounds": int(final["rounds_done"]), "at": now_iso(), "finalize_only": True}]
    # 2단계 학습기는 최종 평가 훅의 결과 파일(phase.csv 등)도 최종 평가의 일부로 본다.
    # 1단계 학습기는 추가 파일이 없으므로 예전처럼 eval 파일이 빠졌을 때만 학습기를 만든다.
    required = ("eval.csv", "eval_deals.csv.gz", *final_result_files(session.config))
    if missing_result_files(session.result_dir, required):
        recorder = CsvRecorder(session.log_dir, truncate_after=int(final["rounds_done"]))
        try:
            trainer = session.make_trainer(recorder, dependency_checkpoints)
            trainer.load(session.store.final_dir(run_id))
            session.final_evaluation(trainer)
        finally:
            recorder.close()
    return session.finish(int(final["rounds_done"]), float(final["train_seconds"]))


def main_run(run_id: str, *, quick: bool, fresh: bool, allow_dirty: bool, ignore_owner: bool) -> int:
    """명령줄에서 부를 때. 거부·설정 파일 오류 메시지는 cli.main이 한곳에서 보여 준다."""
    try:
        run_experiment(run_id, quick=quick, fresh=fresh, allow_dirty=allow_dirty, ignore_owner=ignore_owner)
    except KeyboardInterrupt:
        return 130      # Ctrl+C의 관례적 종료 코드. 같은 명령으로 이어서 돌릴 수 있음
    return 0
