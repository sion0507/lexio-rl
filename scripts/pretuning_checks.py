"""1단계 튜닝 전 확인 (#31): Q-18 고정값 발산 확인, Q-09 학습 길이 파일럿.

탐색적 개발 실험용 스크립트다. 실행기(`lexio_rl.experiments run`)를 쓰지 않고 학습기를
직접 부르며, 정식 결과(`results/<실행 ID>/`)를 만들지 않는다. 평가는 개발 분배
(`DEVELOPMENT_SCHEDULE`)만 쓴다. 상세 로그는 `runs/pretuning/<작업>/`(git 제외)에 남는다.

    python scripts/pretuning_checks.py q18-q  --method sarsa --candidate A --buffer 2048 --seed 900004
    python scripts/pretuning_checks.py q18-ppo --beta 0.2 --seed 900009
    python scripts/pretuning_checks.py q09 --method ppo --candidate A --seed 900013
    python scripts/pretuning_checks.py report

판정 기준은 실행 전에 고정했다(README의 "발산 판정 기준"). 결과를 보고 바꾸지 않는다.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from dataclasses import replace
from pathlib import Path
from random import Random

import torch

from lexio_rl.environment import LexioEnv
from lexio_rl.evaluation import DEVELOPMENT_SCHEDULE, evaluate
from lexio_rl.experiments.environment_info import select_device
from lexio_rl.experiments.interfaces import TrainingContext
from lexio_rl.experiments.registry import resolve_opponent
from lexio_rl.training.mc_q import MonteCarloQTrainer
from lexio_rl.training.network import encode_action, encode_observation
from lexio_rl.training.ppo import (
    PPOAgent, PPOArgmaxAgent, PPOTrainer, check_options, legal_logits_and_values,
)
from lexio_rl.training.q_learning import QLearningTrainer
from lexio_rl.training.sarsa import SarsaTrainer

ROOT = Path(__file__).resolve().parents[1]
LOG_ROOT = ROOT / "runs" / "pretuning"
RESULT_DIR = ROOT / "results" / "spec4-pre-tuning"

TRAINERS = {"mc_q": MonteCarloQTrainer, "sarsa": SarsaTrainer, "q_learning": QLearningTrainer}
# Q 계열 고정값 후보 (순서대로 확인, 앞 후보가 6회 모두 통과하면 채택)
CANDIDATES = {
    "A": {"batch_size": 32, "updates_per_round": 1, "target_update_interval": 100},
    "B": {"batch_size": 64, "updates_per_round": 1, "target_update_interval": 500},
    "C": {"batch_size": 64, "updates_per_round": 1, "target_update_interval": 1000},
}
BUFFER_S, BUFFER_L = 2_048, 32_768

# 판정 기준 (실행 전에 고정)
PROBE_SEED = 900_001
PROBE_STATES = 2_000
Q18_Q_ROUNDS = 3_000
Q18_PPO_ROUNDS = 6_400
PROBE_INTERVAL = 500
FINAL_FRACTION = 0.2
Q_ABS_LIMIT = 2.0
LOSS_RATIO_LIMIT = 10.0
LOSS_MA_WINDOW = 100          # 손실 이동평균 창(업데이트 수). Q 계열은 라운드당 업데이트 1회
KL_LIMIT = 0.5

# Q-09 파일럿
Q09_ROUNDS = 30_000
Q09_EVAL_INTERVAL = 2_500
Q09_EVAL_DEALS = 300


def q_options(method: str, candidate: str, buffer: int, learning_rate: float) -> dict:
    options = {
        "model_dim": 256, "attention_heads": 4, "learning_rate": learning_rate,
        "buffer_capacity": buffer, "epsilon_start": 1.0, "epsilon_end": 0.05,
        "decay_fraction": 0.30, **CANDIDATES[candidate],
    }
    if method == "mc_q":
        del options["target_update_interval"]   # MC Q는 타깃 네트워크가 없음
    return options


def ppo_options(beta: float) -> dict:
    options = {
        "model_dim": 256, "attention_heads": 4, "learning_rate": 3e-4,
        "rounds_per_update": 64, "epochs": 4, "minibatch_size": 256,
        "clip_epsilon": 0.2, "gae_lambda": 0.95, "value_coef": 0.5,
        "entropy_coef": beta, "max_grad_norm": 0.5,
    }
    check_options(options)
    return options


class NullRecorder:
    def log(self, rounds, values) -> None:
        pass

    def close(self) -> None:
        pass


def make_trainer(cls, name: str, seed: int, options: dict, total_rounds: int, device: str):
    log_dir = LOG_ROOT / name
    log_dir.mkdir(parents=True, exist_ok=True)
    context = TrainingContext(
        run_id=name, seed=seed, num_players=3, device=device, options=options,
        recorder=NullRecorder(), log_dir=log_dir, total_rounds=total_rounds,
    )
    return cls(context), log_dir


def probe_states(seed: int = PROBE_SEED, count: int = PROBE_STATES):
    """무작위 대국에서 (관측, 합법 행동) 인코딩을 고정 시드로 모은다."""
    rng = Random(seed)
    states, legal = [], []
    while len(states) < count:
        env = LexioEnv()
        observation = env.reset(3, seed=rng.getrandbits(64))
        while len(states) < count:
            actions = env.legal_actions()
            states.append(encode_observation(observation))
            legal.append([encode_action(a) for a in actions])
            outcome = env.step(rng.choice(actions))
            if outcome.done:
                break
            observation = outcome.observation
    return states, legal


@torch.no_grad()
def probe_q(model, states, legal) -> tuple[float, float]:
    """탐침 상태의 모든 합법 (상태, 행동) Q 평균과 최대 |Q|."""
    model.eval()
    total, count, peak = 0.0, 0, 0.0
    for start in range(0, len(states), 256):
        logits, mask, _ = legal_logits_and_values(
            model, states[start:start + 256], legal[start:start + 256])
        q = logits[mask]
        total += float(q.sum())
        count += q.numel()
        peak = max(peak, float(q.abs().max()))
    return total / count, peak


def params_finite(model) -> bool:
    return all(bool(torch.isfinite(p).all()) for p in model.parameters())


def moving_average_min(values: list[float], window: int) -> float:
    if len(values) < window:
        return min(values)
    running = sum(values[:window])
    best = running
    for i in range(window, len(values)):
        running += values[i] - values[i - window]
        best = min(best, running)
    return best / window


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def log(log_dir: Path, message: str) -> None:
    with (log_dir / "progress.log").open("a", encoding="utf-8") as file:
        file.write(f"{time.strftime('%H:%M:%S')} {message}\n")


# ---------------------------------------------------------------------------
# Q-18
# ---------------------------------------------------------------------------

def run_q18_q(args) -> None:
    name = f"q18-{args.method}-{args.candidate}-b{args.buffer}-s{args.seed}"
    options = q_options(args.method, args.candidate, args.buffer, 3e-4)
    trainer, log_dir = make_trainer(TRAINERS[args.method], name, args.seed, options,
                                    Q18_Q_ROUNDS, args.device)
    states, legal = probe_states()
    losses: list[float] = []
    trace = []
    q_mean, q_abs = probe_q(trainer.model, states, legal)
    trace.append({"round": 0, "q_mean": q_mean, "q_absmax": q_abs, "params_finite": True})
    nonfinite = None
    started = time.perf_counter()
    for round_ in range(1, Q18_Q_ROUNDS + 1):
        try:
            stats = trainer.train(1)
        except FloatingPointError as error:   # 학습기가 NaN/Inf 손실을 감지함 → 발산으로 기록
            nonfinite = f"round {round_}: {error}"
            break
        losses.append(stats["mc_q_loss" if args.method == "mc_q" else "td_loss"])
        if round_ % PROBE_INTERVAL == 0:
            finite = params_finite(trainer.model)
            q_mean, q_abs = probe_q(trainer.model, states, legal)
            trace.append({"round": round_, "q_mean": q_mean, "q_absmax": q_abs,
                          "params_finite": finite,
                          "loss_window_mean": statistics.fmean(losses[-PROBE_INTERVAL:])})
            log(log_dir, f"round {round_} q_mean={q_mean:.4f} q_absmax={q_abs:.4f} "
                         f"loss={trace[-1]['loss_window_mean']:.5f}")
            if not finite or not math.isfinite(q_abs):
                nonfinite = f"round {round_}: parameters or Q not finite"
                break
    seconds = time.perf_counter() - started
    cutoff = Q18_Q_ROUNDS * (1 - FINAL_FRACTION)
    result = {
        "task": "Q-18", "name": name, "method": args.method, "candidate": args.candidate,
        "buffer": args.buffer, "seed": args.seed, "learning_rate": 3e-4,
        "rounds_planned": Q18_Q_ROUNDS, "rounds_done": len(losses), "device": args.device,
        "train_seconds": seconds, "options": options, "trace": trace, "nonfinite": nonfinite,
    }
    if nonfinite is None:
        final_abs = max(t["q_absmax"] for t in trace if t["round"] > cutoff)
        final_loss = statistics.fmean(losses[int(cutoff):])
        ma_min = moving_average_min(losses, LOSS_MA_WINDOW)
        result.update(final_q_absmax=final_abs, final_loss_mean=final_loss, loss_ma_min=ma_min,
                      loss_ratio=final_loss / ma_min if ma_min > 0 else math.inf)
        reasons = []
        if final_abs > Q_ABS_LIMIT:
            reasons.append(f"마지막 20% 최대 |Q| {final_abs:.3f} > {Q_ABS_LIMIT}")
        if result["loss_ratio"] > LOSS_RATIO_LIMIT:
            reasons.append(f"손실 비 {result['loss_ratio']:.2f} > {LOSS_RATIO_LIMIT}")
    else:
        reasons = [f"NaN/Inf ({nonfinite})"]
    result["diverged"] = bool(reasons)
    result["reasons"] = reasons
    (log_dir / "losses.json").write_text(json.dumps(losses), encoding="utf-8")
    write_json(log_dir / "result.json", result)
    log(log_dir, f"done diverged={result['diverged']} {reasons}")


def run_q18_ppo(args) -> None:
    cv = "" if args.value_coef == 0.5 else f"-cv{args.value_coef}"
    name = f"q18-ppo-beta{args.beta}{cv}-s{args.seed}"
    options = {**ppo_options(args.beta), "value_coef": args.value_coef}
    check_options(options)
    trainer, log_dir = make_trainer(PPOTrainer, name, args.seed, options,
                                    Q18_PPO_ROUNDS, args.device)
    updates = []
    nonfinite = None
    started = time.perf_counter()
    per_update = options["rounds_per_update"]
    for update in range(1, Q18_PPO_ROUNDS // per_update + 1):
        try:
            stats = trainer.train(per_update)
        except FloatingPointError as error:   # 학습기가 NaN/Inf를 감지함 → 발산으로 기록
            nonfinite = f"update {update}: {error}"
            break
        row = {"update": update, "rounds": trainer.rounds_trained,
               **{k: stats[f"ppo_{k}"] for k in
                  ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
                   "explained_variance", "decisions")}}
        updates.append(row)
        if not params_finite(trainer.model) or not all(math.isfinite(v) for v in row.values()):
            nonfinite = f"update {update}: parameters or stats not finite"
            break
        if update % 10 == 0:
            log(log_dir, json.dumps(row))
    seconds = time.perf_counter() - started
    total_updates = Q18_PPO_ROUNDS // per_update
    result = {
        "task": "Q-18", "name": name, "method": "ppo", "beta": args.beta, "seed": args.seed,
        "value_coef": args.value_coef,
        "rounds_planned": Q18_PPO_ROUNDS, "rounds_done": trainer.rounds_trained,
        "device": args.device, "train_seconds": seconds, "options": options,
        "updates": updates, "nonfinite": nonfinite,
    }
    if nonfinite is None:
        kl_max = max(u["approx_kl"] for u in updates)
        value_min = min(u["value_loss"] for u in updates)
        final_value = statistics.fmean(
            u["value_loss"] for u in updates if u["update"] > total_updates * (1 - FINAL_FRACTION))
        result.update(kl_max=kl_max, value_loss_min=value_min, final_value_loss_mean=final_value,
                      value_ratio=final_value / value_min if value_min > 0 else math.inf)
        reasons = []
        if kl_max > KL_LIMIT:
            reasons.append(f"approx_kl 최대 {kl_max:.3f} > {KL_LIMIT}")
        if result["value_ratio"] > LOSS_RATIO_LIMIT:
            reasons.append(f"value_loss 비 {result['value_ratio']:.2f} > {LOSS_RATIO_LIMIT}")
    else:
        reasons = [f"NaN/Inf ({nonfinite})"]
    result["diverged"] = bool(reasons)
    result["reasons"] = reasons
    write_json(log_dir / "result.json", result)
    log(log_dir, f"done diverged={result['diverged']} {reasons}")


# ---------------------------------------------------------------------------
# Q-09
# ---------------------------------------------------------------------------

def run_q09(args) -> None:
    name = f"q09-{args.method}-s{args.seed}"
    if args.method == "ppo":
        cls, options = PPOTrainer, ppo_options(0.05)
    else:   # V1: ε 30%, lr 1e-4, 버퍼 S + Q-18에서 채택한 고정값
        cls, options = TRAINERS[args.method], q_options(args.method, args.candidate, args.buffer, 1e-4)
    trainer, log_dir = make_trainer(cls, name, args.seed, options, Q09_ROUNDS, args.device)
    smart = resolve_opponent("Smart")
    train_seconds = 0.0
    curve = []
    for target in range(Q09_EVAL_INTERVAL, Q09_ROUNDS + 1, Q09_EVAL_INTERVAL):
        started = time.perf_counter()
        trainer.train(target - trainer.rounds_trained)
        train_seconds += time.perf_counter() - started
        started = time.perf_counter()
        # 기록된 결과는 학습기 평가 에이전트가 샘플링이던 67e5c7f 기준. D-89 뒤에도 같은 값을
        # 다시 내도록 PPO는 샘플링 에이전트를 직접 쓴다 (Q 계열은 학습기 그대로 greedy).
        factory = (lambda: PPOAgent(trainer.model)) if args.method == "ppo" else trainer.agent_factory()
        (metrics,) = evaluate(factory, [smart], log_dir / f"eval-{target}",
                              num_players=3, num_deals=Q09_EVAL_DEALS,
                              schedule=DEVELOPMENT_SCHEDULE)
        eval_seconds = time.perf_counter() - started
        half = 1.96 * metrics.score_std / math.sqrt(metrics.rounds)
        curve.append({"round": target, "rounds_evaluated": metrics.rounds,
                      "mean_score": metrics.mean_score, "score_std": metrics.score_std,
                      "ci_low": metrics.mean_score - half, "ci_high": metrics.mean_score + half,
                      "win_rate": metrics.win_rate, "train_seconds": train_seconds,
                      "eval_seconds": eval_seconds})
        log(log_dir, json.dumps(curve[-1]))
        write_json(log_dir / "result.json", {
            "task": "Q-09", "name": name, "method": args.method, "seed": args.seed,
            "device": args.device, "threads": torch.get_num_threads(), "options": options,
            "rounds_planned": Q09_ROUNDS, "curve": curve,
            "complete": target == Q09_ROUNDS,
        })


# ---------------------------------------------------------------------------
# PPO 진단 (Q-09 PPO가 오르지 않은 원인 확인용, 고정값을 정하는 데 쓰지 않음)
# ---------------------------------------------------------------------------

class ScaledRewardPPO(PPOTrainer):
    """진단 전용: 마지막 차례 보상에 reward_scale을 곱함 (src는 그대로)."""

    reward_scale = 1.0

    def _play_round(self):
        return [replace(d, reward=d.reward * self.reward_scale) if d.last else d
                for d in super()._play_round()]


def run_ppo_diag(args) -> None:
    name = f"diag-ppo-cv{args.value_coef}-rs{args.reward_scale}-s{args.seed}"
    options = {**ppo_options(0.05), "value_coef": args.value_coef}
    check_options(options)
    ScaledRewardPPO.reward_scale = args.reward_scale
    trainer, log_dir = make_trainer(ScaledRewardPPO, name, args.seed, options, Q09_ROUNDS,
                                    args.device)
    smart = resolve_opponent("Smart")
    per_update = options["rounds_per_update"]
    train_seconds = 0.0
    updates, curve = [], []
    while trainer.rounds_trained < Q09_ROUNDS:
        # 다음 업데이트 경계와 다음 평가 지점 중 가까운 곳까지 학습한다. 덜 찬 롤아웃은
        # 학습기 안에서 이어지므로 업데이트 시점은 train(2500)으로 돌린 Q-09와 같다.
        next_eval = (trainer.rounds_trained // Q09_EVAL_INTERVAL + 1) * Q09_EVAL_INTERVAL
        chunk = min(per_update - trainer.pending_rounds, next_eval - trainer.rounds_trained)
        started = time.perf_counter()
        stats = trainer.train(chunk)
        train_seconds += time.perf_counter() - started
        if "ppo_entropy" in stats:   # 이번 호출에서 업데이트가 일어났을 때만
            updates.append({"round": trainer.rounds_trained,
                            **{k: stats[f"ppo_{k}"] for k in
                               ("policy_loss", "value_loss", "entropy", "approx_kl",
                                "clip_fraction", "explained_variance")}})
        if trainer.rounds_trained % Q09_EVAL_INTERVAL:
            continue
        window = [u for u in updates if u["round"] > trainer.rounds_trained - Q09_EVAL_INTERVAL]
        row = {"round": trainer.rounds_trained, "train_seconds": train_seconds,
               **{f"{k}_mean": statistics.fmean(u[k] for u in window)
                  for k in ("entropy", "explained_variance", "approx_kl", "value_loss",
                            "clip_fraction")}}
        for label, factory in (("sample", lambda: PPOAgent(trainer.model)),
                               ("argmax", lambda: PPOArgmaxAgent(trainer.model))):
            (m,) = evaluate(factory, [smart], log_dir / f"eval-{label}-{trainer.rounds_trained}",
                            num_players=3, num_deals=Q09_EVAL_DEALS,
                            schedule=DEVELOPMENT_SCHEDULE)
            half = 1.96 * m.score_std / math.sqrt(m.rounds)
            row.update({f"{label}_mean_score": m.mean_score,
                        f"{label}_ci_low": m.mean_score - half,
                        f"{label}_ci_high": m.mean_score + half,
                        f"{label}_win_rate": m.win_rate})
        curve.append(row)
        log(log_dir, json.dumps(row))
        write_json(log_dir / "result.json", {
            "task": "PPO-diag", "name": name, "method": "ppo", "seed": args.seed,
            "value_coef": args.value_coef, "reward_scale": args.reward_scale,
            "device": args.device, "options": options, "rounds_planned": Q09_ROUNDS,
            "curve": curve, "updates": updates, "complete": trainer.rounds_trained == Q09_ROUNDS,
        })
    trainer.save(log_dir / "checkpoint")


# ---------------------------------------------------------------------------
# 결과 정리
# ---------------------------------------------------------------------------

def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(args) -> None:
    results = [json.loads(p.read_text(encoding="utf-8"))
               for p in sorted(LOG_ROOT.glob("*/result.json"))]
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    divergence = []
    for r in (x for x in results if x["task"] == "Q-18"):
        common = {"run": r["name"], "method": r["method"], "seed": r["seed"],
                  "rounds_done": r["rounds_done"], "train_seconds": round(r["train_seconds"], 1)}
        if r["method"] == "ppo":
            row = {**common, "candidate": f"D-82/D-84 c_v={r.get('value_coef', 0.5)}", "buffer": "",
                   "beta": r["beta"],
                   "final_q_absmax": "", "loss_ratio": "",
                   "kl_max": r.get("kl_max", ""), "value_ratio": r.get("value_ratio", "")}
        else:
            row = {**common, "candidate": r["candidate"], "buffer": r["buffer"], "beta": "",
                   "final_q_absmax": r.get("final_q_absmax", ""),
                   "loss_ratio": r.get("loss_ratio", ""), "kl_max": "", "value_ratio": ""}
        row.update(nonfinite=r["nonfinite"] or "", diverged=r["diverged"],
                   reasons="; ".join(r["reasons"]))
        divergence.append(row)
    if divergence:
        _write_csv(RESULT_DIR / "q18_divergence.csv", divergence)
        trace = [{"run": r["name"], **t} for r in results
                 if r["task"] == "Q-18" and r["method"] != "ppo" for t in r["trace"]]
        trace += [{"run": r["name"], **u} for r in results
                  if r["task"] == "Q-18" and r["method"] == "ppo" for u in r["updates"]]
        keys = list(dict.fromkeys(k for row in trace for k in row))
        _write_csv(RESULT_DIR / "q18_trace.csv", [{k: row.get(k, "") for k in keys} for row in trace])
    curves = [{"method": r["method"], "seed": r["seed"], **c}
              for r in results if r["task"] == "Q-09" for c in r["curve"]]
    if curves:
        _write_csv(RESULT_DIR / "q09_curves.csv", curves)
        timing = []
        for r in (x for x in results if x["task"] == "Q-09" and x["curve"]):
            last = r["curve"][-1]
            timing.append({
                "method": r["method"], "seed": r["seed"], "device": r["device"],
                "threads": r["threads"], "rounds": last["round"],
                "train_seconds": round(last["train_seconds"], 1),
                "train_seconds_per_round": last["train_seconds"] / last["round"],
                "eval_seconds_total": round(sum(c["eval_seconds"] for c in r["curve"]), 1),
                "complete": r["complete"],
            })
        timing.sort(key=lambda t: t["train_seconds_per_round"])
        _write_csv(RESULT_DIR / "timing.csv", timing)
    diag = [{"value_coef": r["value_coef"], "reward_scale": r["reward_scale"], "seed": r["seed"], **c}
            for r in results if r["task"] == "PPO-diag" for c in r["curve"]]
    if diag:
        _write_csv(RESULT_DIR / "ppo_diagnostics.csv", diag)
    print(f"wrote {RESULT_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("q18-q", "q18-ppo", "q09", "ppo-diag"):
        p = sub.add_parser(command)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--threads", type=int, default=1)
        p.add_argument("--device", default=None)
        if command == "ppo-diag":
            p.add_argument("--value-coef", type=float, default=0.5)
            p.add_argument("--reward-scale", type=float, default=1.0)
        elif command != "q18-ppo":
            p.add_argument("--method", required=True,
                           choices=[*TRAINERS] + (["ppo"] if command == "q09" else []))
            p.add_argument("--candidate", choices=list(CANDIDATES), default="A")
            p.add_argument("--buffer", type=int, default=BUFFER_S)
        else:
            p.add_argument("--beta", type=float, required=True)
            p.add_argument("--value-coef", type=float, default=0.5)
    sub.add_parser("report")
    args = parser.parse_args()
    if args.command == "report":
        return report(args)
    if not 900_001 <= args.seed:
        raise SystemExit("pre-tuning seeds start at 900001 (no overlap with tuning/main seeds)")
    torch.set_num_threads(args.threads)
    args.device = select_device(args.device or "auto")
    {"q18-q": run_q18_q, "q18-ppo": run_q18_ppo, "q09": run_q09,
     "ppo-diag": run_ppo_diag}[args.command](args)


if __name__ == "__main__":
    main()
