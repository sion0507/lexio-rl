"""Spec 5-5 (#45): the run list check that keeps an S2-B0 run in line with its B0 run (D-104)."""
from pathlib import Path

import pytest

from lexio_rl.experiments.config import ConfigError
from lexio_rl.experiments.run_list import RunSpec
from lexio_rl.experiments.stage2_runs import check_b0_probe_runs

REFERENCE = "S2-Oracle-s2-oracle-s1"


def write_config(configs: Path, name: str, trainer: str, *, players=3, opponents='"Random", "Smart"',
                 final_deals=10, quick_final_deals=1, options=""):
    configs.mkdir(exist_ok=True)
    (configs / f"{name}.toml").write_text(f"""
trainer = "{trainer}"
num_players = {players}
total_rounds = 10
eval_interval = 5

[evaluation]
opponents = [{opponents}]
curve_deals = 2
final_deals = {final_deals}

[trainer_options]
{options}

[quick]
total_rounds = 1
eval_interval = 1
curve_deals = 1
final_deals = {quick_final_deals}
""", encoding="utf-8")


def runs(b0_seed=1, depends_on=("S1-MC-mcq-s1", REFERENCE)):
    return [
        RunSpec("S1-MC-mcq-s1", "S1-MC", "mcq", b0_seed),
        RunSpec(REFERENCE, "S2-Oracle", "s2-oracle", 1),
        RunSpec("S2-B0-s2-b0-s1", "S2-B0", "s2-b0", 1, depends_on=tuple(depends_on)),
    ]


@pytest.fixture
def configs(tmp_path):
    folder = tmp_path / "configs"
    write_config(folder, "mcq", "mc_q")
    write_config(folder, "s2-oracle", "mc_q", options='belief_level = "oracle"')
    write_config(folder, "s2-b0", "b0_probe", options=f'oracle_reference = "{REFERENCE}"')
    return folder


def test_matching_b0_run_passes(configs):
    check_b0_probe_runs(runs(), configs)


def test_b0_run_of_another_seed_is_rejected(configs):
    with pytest.raises(ConfigError, match=r"시드가 다릅니다 \(B0 2, 이 실행 1\)"):
        check_b0_probe_runs(runs(b0_seed=2), configs)


@pytest.mark.parametrize("change,message", [
    ({"players": 4}, "num_players"),
    ({"opponents": '"Random", "Greedy", "Smart"'}, "opponents"),
    ({"final_deals": 20}, r"\[evaluation\] final_deals"),
    ({"quick_final_deals": 2}, "빠른 확인 모드 \\[evaluation\\] final_deals"),
])
def test_final_evaluation_settings_must_equal_the_b0_run(configs, change, message):
    write_config(configs, "s2-b0", "b0_probe", options=f'oracle_reference = "{REFERENCE}"', **change)
    with pytest.raises(ConfigError, match=message):
        check_b0_probe_runs(runs(), configs)


def test_depends_on_must_be_one_b0_run_and_the_reference(configs):
    with pytest.raises(ConfigError, match="depends_on"):
        check_b0_probe_runs(runs(depends_on=("S1-MC-mcq-s1",)), configs)
    with pytest.raises(ConfigError, match="depends_on"):
        check_b0_probe_runs(runs(depends_on=(REFERENCE,)), configs)
