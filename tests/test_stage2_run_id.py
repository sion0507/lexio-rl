"""Spec 5 (#42~#44): stage-2 quick runs through the real Spec 3 runner and Spec 2 harness."""
import csv
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from lexio_rl.experiments.registry import TRAINERS
from lexio_rl.training.mc_q import MonteCarloQTrainer
from test_mc_q_run_id import equal_nested

ROOT = Path(__file__).resolve().parents[1]


def csv_rows(path: Path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def small_base() -> str:
    config = (ROOT / "configs/mc-q-smoke.toml").read_text(encoding="utf-8")
    config = config.replace("model_dim = 256", "model_dim = 32")
    config = config.replace("[quick]\ntotal_rounds = 2\neval_interval = 1",
                            "[quick]\ntotal_rounds = 4\neval_interval = 2")
    assert "model_dim = 32" in config and "total_rounds = 4" in config
    return config


def stage2_config(name: str) -> str:
    return (ROOT / f"configs/{name}.toml").read_text(encoding="utf-8")


def interrupted_then_resumed(repo, monkeypatch, full_id, resume_id, trainer_name="mc_q",
                             trainer_cls=MonteCarloQTrainer):
    code, _, err = repo.cli("run", full_id, "--quick", "--fresh")
    assert code == 0, err

    class InterruptAfterFirstCheckpoint(trainer_cls):
        def train(self, num_rounds):
            if self.rounds_trained == 2:
                raise KeyboardInterrupt("Simulated termination after latest checkpoint")
            return super().train(num_rounds)

    monkeypatch.setitem(TRAINERS, trainer_name, InterruptAfterFirstCheckpoint)
    code, _, _ = repo.cli("run", resume_id, "--quick", "--fresh")
    assert code == 130
    monkeypatch.setitem(TRAINERS, trainer_name, trainer_cls)
    code, output, err = repo.cli("run", resume_id, "--quick")
    assert code == 0, err
    assert "중간 체크포인트에서 이어서" in output
    return repo.root / "runs" / "quick"


ORACLE_ID = "SMOKE-s2-oracle-t-s1"


def stage2_repo(repo, names):
    """Write the small base config and stage-2 smoke configs pointing at this test's Oracle run."""
    repo.write("configs/mc-q-smoke.toml", small_base())
    repo.write("configs/s2-oracle-t.toml",
               stage2_config("s2-oracle-smoke").replace("SMOKE-s2-oracle-smoke-s1", ORACLE_ID))
    for name, source in names.items():
        repo.write(f"configs/{name}.toml", stage2_config(source).replace("SMOKE-s2-oracle-smoke-s1", ORACLE_ID))


def test_s2_oracle_then_b1_quick_runs_write_phase_and_resume_exactly(repo, monkeypatch):
    stage2_repo(repo, {"s2-b1-continuous": "s2-b1-smoke", "s2-b1-resumed": "s2-b1-smoke"})
    full_id, resume_id = "SMOKE-s2-b1-continuous-s3", "SMOKE-s2-b1-resumed-s3"
    repo.write_runs([
        (ORACLE_ID, "SMOKE", "s2-oracle-t", 1, "", ""),
        (full_id, "SMOKE", "s2-b1-continuous", 3, "", ORACLE_ID),
        (resume_id, "SMOKE", "s2-b1-resumed", 3, "", ORACLE_ID),
    ])
    # Without the Oracle reference checkpoint the B1 run stops and names what is needed first.
    code, output, err = repo.cli("run", full_id, "--quick")
    assert code != 0 and ORACLE_ID in output + err
    assert not (repo.root / "runs" / "quick" / full_id / "curve.csv").exists()

    code, _, err = repo.cli("run", ORACLE_ID, "--quick")
    assert code == 0, err
    quick = repo.root / "runs" / "quick"
    oracle_phase = csv_rows(quick / ORACLE_ID / "phase.csv")
    assert len(oracle_phase) == 3 * 40
    assert all(row["agent"] == "MC Q-Oracle" for row in oracle_phase)
    assert all(float(row["oracle_agreement"]) == 1.0 for row in oracle_phase if int(row["decisions"]))

    quick = interrupted_then_resumed(repo, monkeypatch, full_id, resume_id)
    for run_id in (full_id, resume_id):
        folder = quick / run_id
        assert {"meta.json", "curve.csv", "eval.csv", "eval_deals.csv.gz", "phase.csv", "belief.csv"} <= {
            p.name for p in folder.iterdir()}
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        assert meta["status"] == "finished" and meta["config"]["trainer_options"]["belief_level"] == "b1"
    assert not (repo.root / "results").exists()      # quick results never enter results/ (D-65)
    # Quick checkpoints live apart from official ones, so they never satisfy official dependencies.
    assert not (repo.root / "checkpoints").exists()

    snapshots = [torch.load(quick / "checkpoints" / run_id / "final" / "mc_q.pt", weights_only=True)
                 for run_id in (full_id, resume_id)]
    equal_nested(*snapshots)
    assert csv_rows(quick / resume_id / "curve.csv") == csv_rows(quick / full_id / "curve.csv")
    summaries = csv_rows(quick / resume_id / "eval.csv")
    assert {row["opponent"] for row in summaries} == {"Random", "Greedy", "Smart"}
    assert all(row["agent"] == "MC Q-B1" for row in summaries)
    phase = csv_rows(quick / resume_id / "phase.csv")
    assert phase == csv_rows(quick / full_id / "phase.csv")
    assert [row["opponent"] for row in phase[::40]] == ["Random", "Greedy", "Smart"]
    decisions = sum(int(row["decisions"]) for row in phase)
    import gzip
    with gzip.open(quick / resume_id / "eval_deals.csv.gz", "rt", encoding="utf-8", newline="") as file:
        assert decisions == sum(int(row["decision_count"]) for row in csv.DictReader(file))


def test_finalize_only_rewrites_a_missing_phase_file(repo, monkeypatch):
    stage2_repo(repo, {})
    repo.write_runs([(ORACLE_ID, "SMOKE", "s2-oracle-t", 1, "", "")])
    code, _, err = repo.cli("run", ORACLE_ID, "--quick")
    assert code == 0, err
    folder = repo.root / "runs" / "quick" / ORACLE_ID
    expected = csv_rows(folder / "phase.csv")
    (folder / "phase.csv").unlink()
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    meta["status"] = "running"
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    code, output, err = repo.cli("run", ORACLE_ID, "--quick")
    assert code == 0, err
    assert "마무리만" in output
    assert csv_rows(folder / "phase.csv") == expected


def test_s2_b2_quick_run_with_warmup_writes_belief_and_resumes_exactly(repo, monkeypatch):
    stage2_repo(repo, {"s2-b1-smoke": "s2-b1-smoke"})
    for name in ("s2-b2-continuous", "s2-b2-resumed"):
        config = stage2_config("s2-b2-smoke").replace("belief_warmup_rounds = 0", "belief_warmup_rounds = 1")
        config = config.replace("[quick]\ntotal_rounds = 2\neval_interval = 1", "[quick]\ntotal_rounds = 4\neval_interval = 2")
        assert "belief_warmup_rounds = 1" in config and "total_rounds = 4" in config
        repo.write(f"configs/{name}.toml", config)
    full_id, resume_id = "SMOKE-s2-b2-continuous-s5", "SMOKE-s2-b2-resumed-s5"
    repo.write_runs([
        (ORACLE_ID, "SMOKE", "s2-oracle-t", 1, "", ""),
        (full_id, "SMOKE", "s2-b2-continuous", 5, "", ORACLE_ID),
        (resume_id, "SMOKE", "s2-b2-resumed", 5, "", ORACLE_ID),
    ])
    code, _, err = repo.cli("run", ORACLE_ID, "--quick")
    assert code == 0, err
    quick = interrupted_then_resumed(repo, monkeypatch, full_id, resume_id)

    for run_id in (full_id, resume_id):
        files = {p.name for p in (quick / run_id).iterdir()}
        assert {"meta.json", "curve.csv", "eval.csv", "eval_deals.csv.gz", "phase.csv", "belief.csv"} <= files
        meta = json.loads((quick / run_id / "meta.json").read_text(encoding="utf-8"))
        assert meta["rounds_done"] == 4            # the warmup round is part of the 4 rounds (D-36)
    snapshots = [torch.load(quick / "checkpoints" / run_id / "final" / "mc_q.pt", weights_only=True)
                 for run_id in (full_id, resume_id)]
    equal_nested(*snapshots)
    assert snapshots[0]["b2"]["updates"] > 0
    curve = csv_rows(quick / resume_id / "curve.csv")
    assert curve == csv_rows(quick / full_id / "curve.csv")
    accuracy = {int(row["rounds"]): row["belief_accuracy"] for row in curve}
    assert accuracy[0] == "" and float(accuracy[2]) < 0 and float(accuracy[4]) < 0
    belief = csv_rows(quick / resume_id / "belief.csv")
    assert belief == csv_rows(quick / full_id / "belief.csv")
    assert {row["source"] for row in belief} == {"b1_baseline", "b2_classifier"}
    assert {row["context"] for row in belief} == {"selfplay", "smart"}
    assert all(row["agent"] == "MC Q-B2" for row in belief)
    smart_all = [row for row in belief if row["context"] == "smart" and row["situation"] == "all"]
    import gzip
    with gzip.open(quick / resume_id / "eval_deals.csv.gz", "rt", encoding="utf-8", newline="") as file:
        smart_decisions = sum(int(r["decision_count"]) for r in csv.DictReader(file) if r["opponent"] == "Smart")
    assert all(int(row["decisions"]) == smart_decisions for row in smart_all)
    log = csv_rows(quick / resume_id / "logs" / "train_log.csv")
    assert any(row["key"] == "b2_classifier_loss" for row in log)


def test_s2_oracle_quick_run_resumes_exactly(repo, monkeypatch):
    repo.write("configs/mc-q-smoke.toml", small_base())
    full_id, resume_id = "SMOKE-s2-oracle-continuous-s1", "SMOKE-s2-oracle-resumed-s1"
    for run_id, name in ((full_id, "s2-oracle-continuous"), (resume_id, "s2-oracle-resumed")):
        # Each seed-1 Oracle run is its own agreement reference (D-101).
        repo.write(f"configs/{name}.toml",
                   stage2_config("s2-oracle-smoke").replace("SMOKE-s2-oracle-smoke-s1", run_id))
    repo.write_runs([
        (full_id, "SMOKE", "s2-oracle-continuous", 1, "", ""),
        (resume_id, "SMOKE", "s2-oracle-resumed", 1, "", ""),
    ])
    quick = interrupted_then_resumed(repo, monkeypatch, full_id, resume_id)
    snapshots = [torch.load(quick / "checkpoints" / run_id / "final" / "mc_q.pt", weights_only=True)
                 for run_id in (full_id, resume_id)]
    snapshots[0]["options"].pop("oracle_reference")
    snapshots[1]["options"].pop("oracle_reference")
    equal_nested(*snapshots)
    assert csv_rows(quick / resume_id / "curve.csv") == csv_rows(quick / full_id / "curve.csv")
    assert csv_rows(quick / resume_id / "phase.csv") == csv_rows(quick / full_id / "phase.csv")
    assert not (quick / resume_id / "belief.csv").exists()


def test_s2_b0_quick_run_reevaluates_b0_unchanged_and_resumes_exactly(repo, monkeypatch):
    import hashlib
    from lexio_rl.training.b0_probe import B0ProbeTrainer

    stage2_repo(repo, {})
    b0_id = "SMOKE-mc-q-b0-s7"
    repo.write("configs/mc-q-b0.toml", small_base())
    for name in ("s2-b0-continuous", "s2-b0-resumed"):
        config = stage2_config("s2-b0-smoke").replace("SMOKE-s2-oracle-smoke-s1", ORACLE_ID)
        config = config.replace("[quick]\ntotal_rounds = 2\neval_interval = 1", "[quick]\ntotal_rounds = 4\neval_interval = 2")
        assert "total_rounds = 4" in config
        repo.write(f"configs/{name}.toml", config)
    full_id, resume_id = "SMOKE-s2-b0-continuous-s7", "SMOKE-s2-b0-resumed-s7"
    deps = f"{b0_id};{ORACLE_ID}"
    repo.write_runs([
        (b0_id, "SMOKE", "mc-q-b0", 7, "", ""),
        (ORACLE_ID, "SMOKE", "s2-oracle-t", 1, "", ""),
        (full_id, "SMOKE", "s2-b0-continuous", 7, "", deps),
        (resume_id, "SMOKE", "s2-b0-resumed", 7, "", deps),
    ])
    code, _, err = repo.cli("run", b0_id, "--quick")
    assert code == 0, err
    # Without the Oracle reference the S2-B0 run stops before doing anything.
    code, output, err = repo.cli("run", full_id, "--quick")
    assert code != 0 and ORACLE_ID in output + err
    code, _, err = repo.cli("run", ORACLE_ID, "--quick")
    assert code == 0, err

    quick = repo.root / "runs" / "quick"

    def hashes(folder):
        return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(folder.rglob("*")) if p.is_file() and "logs" not in p.parts}

    stage1_before = hashes(quick / b0_id), hashes(quick / "checkpoints" / b0_id)
    quick = interrupted_then_resumed(repo, monkeypatch, full_id, resume_id,
                                     trainer_name="b0_probe", trainer_cls=B0ProbeTrainer)
    assert (hashes(quick / b0_id), hashes(quick / "checkpoints" / b0_id)) == stage1_before

    for run_id in (full_id, resume_id):
        files = {p.name for p in (quick / run_id).iterdir()}
        assert {"meta.json", "curve.csv", "eval.csv", "eval_deals.csv.gz", "phase.csv", "probe.csv"} <= files
        assert "belief.csv" not in files
    snapshots = [torch.load(quick / "checkpoints" / run_id / "final" / "b0_probe.pt", weights_only=True)
                 for run_id in (full_id, resume_id)]
    equal_nested(*snapshots)
    for name in ("curve.csv", "phase.csv", "probe.csv"):
        assert csv_rows(quick / resume_id / name) == csv_rows(quick / full_id / name)

    def without_time(rows):
        return [{k: v for k, v in row.items() if "time" not in k} for row in rows]

    import gzip
    def deals(run_id):
        with gzip.open(quick / run_id / "eval_deals.csv.gz", "rt", encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    # Same frozen policy, same deals and seats: the stage-1 evaluation repeats exactly.
    assert without_time(csv_rows(quick / resume_id / "eval.csv")) == without_time(csv_rows(quick / b0_id / "eval.csv"))
    assert without_time(deals(resume_id)) == without_time(deals(b0_id))
    probe = csv_rows(quick / resume_id / "probe.csv")
    assert {row["source"] for row in probe} == {"b0_probe"} and all(row["agent"] == "MC Q" for row in probe)
