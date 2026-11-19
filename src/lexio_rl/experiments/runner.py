"""진입점: 실행 ID 하나로 학습·평가 전체를 돌린다 (05-experiments.md 8절 흐름 3·4번).

    python -m lexio_rl.experiments run S1-PPO-T3-s2           # 본 실행
    python -m lexio_rl.experiments run FAKE-smoke-s0 --quick  # 빠른 확인 모드

한 실행이 하는 일 (순서대로)
 1. 실행 목록에서 그 줄을 찾고, 설정 파일을 읽는다
 2. 선행 실행의 최종 체크포인트가 있는지 확인한다. 없으면 무엇이 먼저 필요한지 알려 주고 멈춘다
 3. 장치(GPU/CPU)를 고르고 시드를 고정한다
 4. 중간 체크포인트가 있으면 거기서부터 이어서 돌린다 (--fresh면 처음부터)
 5. `eval_interval` 라운드마다: 학습 → 학습 곡선용 평가 → curve.csv 갱신 → 중간 체크포인트 저장
 6. 다 학습하면 최종 평가(eval.csv, eval_deals.csv.gz) → 최종 체크포인트 → meta.json 완료 기록
 7. 실행 목록의 상태를 `실행 중` → `완료`로 바꾼다 (커밋·push는 직접)

빠른 확인 모드(--quick)
- 설정 파일의 [quick] 값으로 아주 작게 돌린다 (몇 분 안에 결과 파일까지)
- 결과는 git에 안 올라가는 runs/quick/<실행 ID>/에, 체크포인트는 runs/quick/checkpoints/에 둔다
- 실행 목록의 상태는 바꾸지 않는다
- 스펙 2 하네스가 아직 없으면 가짜 평가기를 쓴다 (숫자는 가짜, 파일 형식 확인용)
"""

import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .checkpoints import CheckpointStore, default_store, write_progress
from .config import ExperimentConfig, load_config
from .environment_info import device_description, git_commit, seed_everything, select_device, system_info
from .evaluation_adapter import HarnessEvaluator, harness_available
from .fake import FakeEvaluator
from .interfaces import Evaluator, Trainer, TrainingContext
from .paths import RepoPaths
from .recorder import CsvRecorder
from .registry import get_trainer_factory
from .results import CurvePoint, now_iso, read_curve, read_meta, write_curve, write_meta
from .run_list import STATUS_DONE, STATUS_RUNNING, RunSpec, find_run, load_run_list, set_status


class DependencyMissingError(RuntimeError):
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


def check_dependencies(run: RunSpec, runs: list[RunSpec], store: CheckpointStore) -> dict[str, Path]:
    """선행 실행이 모두 끝났는지(최종 체크포인트가 있는지) 확인하고, 그 폴더들을 돌려준다."""
    missing = [dependency for dependency in run.depends_on if not store.has_final(dependency)]
    if missing:
        lines = []
        for dependency in missing:
            other = find_run(runs, dependency)
            who = other.owner or "담당자 없음"
            lines.append(f"  - {dependency} (상태: {other.status}, 담당: {who})")
        raise DependencyMissingError(
            f"{run.run_id}를 시작하려면 아래 실행의 최종 체크포인트가 먼저 필요합니다.\n"
            + "\n".join(lines)
            + f"\n체크포인트를 찾은 위치: {store.describe()}"
            + "\n다른 팀원이 돌렸다면 체크포인트를 받아 그 위치에 넣어 주세요 (공유 방법은 Q-16)."
        )
    return {dependency: store.final_dir(dependency) for dependency in run.depends_on}


def choose_evaluator(config: ExperimentConfig) -> tuple[Evaluator, str]:
    """설정에 따라 평가기를 고른다. 학습을 시작하기 '전에' 골라서, 몇 시간 학습한 뒤에야
    평가기가 없다는 걸 알게 되는 일을 막는다."""
    if config.evaluation.evaluator == "fake":
        return FakeEvaluator(), "fake"
    if harness_available():
        return HarnessEvaluator(), "harness"
    if config.quick:
        _say("주의: 스펙 2 평가 하네스가 없어 가짜 평가기를 씁니다. 점수는 가짜이고 파일 형식 확인용입니다.")
        return FakeEvaluator(), "fake"
    raise RuntimeError(
        "스펙 2의 평가 하네스(lexio_rl.evaluation)가 없어 본 실행을 시작할 수 없습니다. "
        "9-evaluation-harness가 main에 합쳐진 뒤 실행하거나 --quick으로 확인만 하세요."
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


def run_experiment(
    run_id: str,
    *,
    quick: bool = False,
    fresh: bool = False,
    update_status: bool = True,
    paths: RepoPaths | None = None,
    store: CheckpointStore | None = None,
    evaluator: Evaluator | None = None,
) -> RunOutcome:
    """실행 하나를 끝까지 돌린다. 테스트에서는 paths·store·evaluator를 바꿔 끼울 수 있다."""
    paths = paths or RepoPaths.discover()
    runs = load_run_list(paths.run_list)
    run = find_run(runs, run_id)
    config = load_config(paths.configs, run.config, quick=quick)

    # 빠른 확인 모드는 체크포인트도 따로 둔다 (가짜 체크포인트가 본 실행의 선행 조건을 채우지 않게).
    if store is None:
        store = CheckpointStore(paths.runs / "quick" / "checkpoints") if quick else default_store(paths.checkpoints)
    result_dir = paths.result_dir(run_id, quick=quick)
    log_dir = paths.log_dir(run_id, quick=quick)

    # 2. 선행 실행 확인
    dependency_checkpoints = check_dependencies(run, runs, store)

    # 이미 끝난 실행이면 다시 돌리지 않는다 (실수로 몇 시간짜리를 또 돌리는 것 방지).
    if store.has_final(run_id) and not fresh:
        _say(f"{run_id}는 이미 끝났습니다 (최종 체크포인트 있음). 처음부터 다시 돌리려면 --fresh를 쓰세요.")
        progress = store.read_progress(store.final_dir(run_id)) or {}
        return RunOutcome(run_id, result_dir, int(progress.get("rounds_done", 0)), already_finished=True)

    if evaluator is None:
        evaluator, evaluator_name = choose_evaluator(config)
    else:
        evaluator_name = type(evaluator).__name__

    # 3. 장치와 시드
    device = select_device()
    seed_everything(run.seed)

    # 4. 이어서 돌리기: 중간 체크포인트의 progress.json에서 몇 라운드까지 했는지 읽는다.
    progress = None if fresh else store.read_progress(store.latest_dir(run_id))
    if fresh:
        for stale in (result_dir, log_dir, store.run_dir(run_id)):
            if stale.exists():
                shutil.rmtree(stale)
    rounds_done = int(progress["rounds_done"]) if progress else 0
    train_seconds = float(progress["train_seconds"]) if progress else 0.0

    recorder = CsvRecorder(log_dir, truncate_after=rounds_done)
    context = TrainingContext(
        run_id=run_id, seed=run.seed, num_players=config.num_players, device=device,
        options=config.trainer_options, recorder=recorder, log_dir=log_dir,
        dependency_checkpoints=dependency_checkpoints,
    )
    trainer = get_trainer_factory(config.trainer)(context)
    if progress:
        trainer.load(store.latest_dir(run_id))
        _say(f"{run_id}: 중간 체크포인트에서 이어서 돌립니다 ({rounds_done}/{config.total_rounds} 라운드)")

    # 체크포인트 이후의 학습 곡선 점은 다시 학습하면서 새로 만들어지므로 버린다.
    curve = [point for point in read_curve(result_dir) if point.rounds <= rounds_done] if progress else []

    meta: dict[str, Any] = {
        "run_id": run_id,
        "experiment": run.experiment,
        "config_name": run.config,
        "config": config.to_dict(),
        "seed": run.seed,
        "owner": run.owner,
        "depends_on": list(run.depends_on),
        "git": git_commit(paths.root),
        "device": device_description(device),
        **system_info(),
        "evaluator": evaluator_name,
        "checkpoint_location": store.describe() if not quick else "runs/quick/checkpoints",
        "started_at": now_iso(),
        "finished_at": None,
        "total_train_seconds": train_seconds,
        "rounds_done": rounds_done,
        "resumed_from_rounds": [],
        "status": "running",
    }
    if progress and (result_dir / "meta.json").is_file():
        previous = read_meta(result_dir)
        meta["started_at"] = previous.get("started_at", meta["started_at"])
        meta["resumed_from_rounds"] = [*previous.get("resumed_from_rounds", []), rounds_done]
    write_meta(result_dir, meta)

    if update_status and not quick:
        set_status(paths.run_list, run_id, STATUS_RUNNING)

    def save_latest() -> None:
        staging = store.staging_dir(run_id, "latest")
        trainer.save(staging)
        write_progress(staging, {"rounds_done": rounds_done, "train_seconds": train_seconds})
        store.commit(run_id, staging, "latest")

    try:
        # 학습 전 상태(0라운드)도 학습 곡선의 첫 점으로 남긴다.
        if rounds_done == 0:
            curve.extend(_evaluate_for_curve(trainer, evaluator, config, 0, log_dir))
            write_curve(result_dir, curve)

        # 5. 학습 → 평가 → 저장 반복
        while rounds_done < config.total_rounds:
            chunk = min(config.eval_interval, config.total_rounds - rounds_done)
            started = time.perf_counter()
            stats = trainer.train(chunk)
            train_seconds += time.perf_counter() - started
            rounds_done += chunk
            recorder.log(rounds_done, stats)

            curve.extend(_evaluate_for_curve(trainer, evaluator, config, rounds_done, log_dir))
            write_curve(result_dir, curve)
            save_latest()   # curve.csv를 쓴 '뒤'에 저장해야 이어서 돌릴 때 곡선과 체크포인트가 맞음
            meta.update(rounds_done=rounds_done, total_train_seconds=round(train_seconds, 3))
            write_meta(result_dir, meta)
            _say(f"{run_id}: {rounds_done}/{config.total_rounds} 라운드 학습, 학습 시간 {train_seconds:.1f}초")

        # 6. 최종 평가: eval.csv, eval_deals.csv.gz를 결과 폴더에 바로 쓴다.
        _say(f"{run_id}: 최종 평가 (평가 분배 {config.evaluation.final_deals}개 × 좌석 {config.num_players})")
        evaluator.evaluate(
            trainer.agent_factory(), config.evaluation.opponents, result_dir,
            num_players=config.num_players, num_deals=config.evaluation.final_deals,
        )
        staging = store.staging_dir(run_id, "final")
        trainer.save(staging)
        write_progress(staging, {"rounds_done": rounds_done, "train_seconds": train_seconds, "finished": True})
        store.commit(run_id, staging, "final")
    except BaseException:
        # Ctrl+C나 오류로 멈춰도 마지막 중간 체크포인트는 남아 있다. 같은 명령으로 다시 실행하면 이어서 돈다.
        meta.update(status="interrupted", rounds_done=rounds_done, total_train_seconds=round(train_seconds, 3))
        write_meta(result_dir, meta)
        _say(f"{run_id}: 중단됨. 같은 명령을 다시 실행하면 {rounds_done}라운드 근처부터 이어서 돌립니다.")
        raise
    finally:
        recorder.close()

    meta.update(status="finished", finished_at=now_iso(), rounds_done=rounds_done, total_train_seconds=round(train_seconds, 3))
    write_meta(result_dir, meta)
    if update_status and not quick:
        set_status(paths.run_list, run_id, STATUS_DONE)

    where = result_dir.relative_to(paths.root) if result_dir.is_relative_to(paths.root) else result_dir
    _say(f"{run_id}: 완료. 결과: {where}")
    if not quick:
        _say("결과 폴더와 experiments/runs.csv를 커밋·push하면 팀원이 합칠 수 있습니다.")
    return RunOutcome(run_id, result_dir, rounds_done)


def main_run(run_id: str, *, quick: bool, fresh: bool, update_status: bool) -> int:
    """명령줄에서 부를 때: 사람이 읽을 오류 메시지만 보여 주고 종료 코드를 돌려준다."""
    try:
        run_experiment(run_id, quick=quick, fresh=fresh, update_status=update_status)
    except (DependencyMissingError, FileNotFoundError, KeyError, LookupError, ValueError, RuntimeError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"[lexio-exp] 실행할 수 없습니다: {message}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0
