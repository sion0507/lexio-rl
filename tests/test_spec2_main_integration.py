"""스펙 2(평가 하네스·동결 Smart)와 스펙 3(실행 체계)이 main에서 실제로 맞물리는지 확인한다.

다른 스펙 3 테스트는 빠르게 돌리려고 하네스 대역(experiment_repo.install_stub_harness)을 쓴다.
여기서는 대역 없이 실제 `lexio_rl.evaluation`과 D-73의 SmartD-v1으로 정식 실행을 끝까지 돌린다.
"""

import csv
import gzip
import tomllib
from pathlib import Path

from experiment_repo import OWNER

from lexio_rl.agents import SmartAgent
from lexio_rl.experiments.registry import resolve_opponent
from lexio_rl.experiments.results import EVALUATOR_HARNESS, missing_result_files, read_meta


def test_existing_registry_resolves_production_smart():
    factory = resolve_opponent("Smart")
    assert factory is SmartAgent
    assert factory().variant == "D" and factory().name == "Smart"


def test_formal_run_uses_real_harness_and_production_smart(repo):
    repo.write(
        "configs/three.toml",
        'extends = "tiny-base"\ntotal_rounds = 2\neval_interval = 1\n'
        '[evaluation]\nopponents = ["Random", "Greedy", "Smart"]\n',
    )
    repo.write_runs([("SMART-three-s0", "SMART", "three", 0, OWNER, "")])
    repo.commit("세 상대 설정")

    code, _, err = repo.cli("run", "SMART-three-s0")
    assert code == 0, err
    result = repo.result("SMART-three-s0")
    assert missing_result_files(result) == []
    meta = read_meta(result)
    assert meta["status"] == "finished" and meta["evaluator"] == EVALUATOR_HARNESS
    with (result / "eval.csv").open(encoding="utf-8", newline="") as source:
        assert [row["opponent"] for row in csv.DictReader(source)] == ["Random", "Greedy", "Smart"]
    with gzip.open(result / "eval_deals.csv.gz", "rt", encoding="utf-8", newline="") as source:
        assert len(list(csv.DictReader(source))) == 3 * 2 * 3     # 상대 3 × 분배 2 × 좌석 3


def test_committed_configs_name_all_three_spec2_opponents():
    """저장소의 설정 파일이 스펙 2의 세 상대를 모두 평가 상대로 쓴다 (05-experiments.md 3절, D-19)."""
    configs = Path(__file__).resolve().parents[1] / "configs"
    for path in sorted(configs.glob("*.toml")):
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        opponents = data.get("evaluation", {}).get("opponents")
        if opponents is not None:
            # B4 수읽기 평가는 Smart 상대만 (D-38, D-128)
            expected = ["Smart"] if data.get("trainer") == "b4_search" else ["Random", "Greedy", "Smart"]
            assert opponents == expected, path.name
