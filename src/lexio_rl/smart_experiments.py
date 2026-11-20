"""Predeclared development selection followed by one-shot final validation."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import subprocess
from collections import defaultdict
from dataclasses import asdict
from functools import partial
from math import sqrt
from pathlib import Path
from statistics import mean, median, pstdev, stdev

from .agents import GreedyAgent, RandomAgent
from ._legacy_agents import SmartAgent
from .environment import ActionKind, LexioEnv
from .evaluation import (
    CONFIRMATION_SCHEDULE, DEVELOPMENT_SCHEDULE, DEFAULT_NUM_DEALS,
    agent_rng, evaluate, evaluation_deal,
)
from .smart_candidates import ExperimentalSmartAgent, OriginalSmartAgent, two_count, weighted_count

POLICIES = {
    "Random": RandomAgent, "Greedy": GreedyAgent, "Original": OriginalSmartAgent,
    **{variant: partial(ExperimentalSmartAgent, variant) for variant in ("A", "B", "C", "D")},
}
DEVELOPMENT_DEALS = 1000
CONFIRMATION_DEALS = 1000
Z_95 = 1.959963984540054
SELECTION_RULE = (
    "Eligible A/B/C (plus the one separately declared D extension): paired improvement over Original lower95>0 against both opponents; "
    "mean against Greedy lower95>0; loss<=-100 frequency no higher than Original for either opponent. "
    "Choose maximal minimum opponent mean, then mean across opponents, then lower worst tail frequency, then A/B/C/D order. "
    "No eligible candidate => no selection or official evaluation. No final retuning."
)


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def source_fingerprint() -> dict[str, str]:
    names = ("agents.py", "smart_candidates.py", "evaluation.py", "smart_experiments.py",
             "_round.py", "_combinations.py", "_tiles.py", "environment.py")
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_text(encoding="utf-8").encode()).hexdigest() for name in names}


def provenance() -> dict:
    return {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "python": platform.python_version(), "platform": platform.platform(),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"), "source_fingerprint": source_fingerprint(),
        "frozen": False, "approval_required": True,
    }


def interval(values: list[float]) -> dict[str, float]:
    if len(values) < 2:
        raise ValueError("At least two independent deals are required")
    center = mean(values)
    radius = Z_95 * stdev(values) / sqrt(len(values))
    return {"mean": center, "ci_low": center - radius, "ci_high": center + radius}


def load_rows(folder: Path) -> list[dict]:
    with gzip.open(folder / "eval_deals.csv.gz", "rt", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def deal_means(rows: list[dict]) -> dict[int, float]:
    groups = defaultdict(dict)
    for row in rows:
        deal, seat = int(row["deal_id"]), int(row["seat"])
        if seat in groups[deal]:
            raise ValueError("Duplicate deal/seat")
        groups[deal][seat] = int(row["score"])
    if any(set(seats) != {0, 1, 2} for seats in groups.values()):
        raise ValueError("Incomplete seat rotation")
    return {deal: mean(seats.values()) for deal, seats in sorted(groups.items())}


def summarize(folder: Path, phase: str, policy: str, opponent: str) -> dict:
    rows = load_rows(folder)
    scores = [int(row["score"]) for row in rows]
    values = deal_means(rows)
    with (folder / "eval.csv").open(encoding="utf-8", newline="") as file:
        summary = next(csv.DictReader(file))
    assert float(summary["mean_score"]) == mean(scores)
    assert float(summary["score_std"]) == pstdev(scores)
    assert float(summary["win_rate"]) == sum(int(row["rank"]) == 1 for row in rows) / len(rows)
    return {
        "phase": phase, "policy": policy, "agent": summary["agent"], "opponent": opponent,
        "deals": len(values), "rounds": len(rows), "mean_score": mean(scores),
        "score_std": pstdev(scores), "win_rate": float(summary["win_rate"]),
        "median_score": median(scores), "loss_le_50": sum(score <= -50 for score in scores) / len(scores),
        "loss_le_100": sum(score <= -100 for score in scores) / len(scores),
        "worst_score": min(scores), "ci_low": interval(list(values.values()))["ci_low"],
        "ci_high": interval(list(values.values()))["ci_high"],
        "decision_time_seconds": float(summary["decision_time_seconds"]),
    }


def paired(folder: Path, reference: Path) -> dict:
    actual, baseline = deal_means(load_rows(folder)), deal_means(load_rows(reference))
    if actual.keys() != baseline.keys():
        raise ValueError("Paired schedules do not match")
    return interval([actual[key] - baseline[key] for key in actual])


def run_match(root: Path, phase: str, policy: str, opponent: str, deals: int, schedule) -> dict:
    folder = root / phase / f"{policy}-v-{opponent}"
    if folder.exists():
        raise FileExistsError(f"Refusing to overwrite an experiment: {folder}")
    print(f"{phase}: {policy} v {opponent}, {deals} deals", flush=True)
    evaluate(POLICIES[policy], [POLICIES[opponent]], folder, num_deals=deals, schedule=schedule)
    result = summarize(folder, phase, policy, opponent)
    print(json.dumps(result), flush=True)
    return result


def choose_candidate(comparison: list[dict], differences: list[dict]) -> str | None:
    metrics = {(row["policy"], row["opponent"]): row for row in comparison}
    improvements = {(row["policy"], row["opponent"]): row for row in differences if row["reference"] == "Original"}
    eligible = []
    for policy in ("A", "B", "C", "D"):
        if (policy, "Random") not in metrics:
            continue
        if all(
            improvements[policy, opponent]["ci_low"] > 0
            and metrics[policy, opponent]["loss_le_100"] <= metrics["Original", opponent]["loss_le_100"]
            for opponent in ("Random", "Greedy")
        ) and metrics[policy, "Greedy"]["ci_low"] > 0:
            eligible.append(policy)
    if not eligible:
        return None
    return min(eligible, key=lambda policy: (
        -min(metrics[policy, opponent]["mean_score"] for opponent in ("Random", "Greedy")),
        -mean(metrics[policy, opponent]["mean_score"] for opponent in ("Random", "Greedy")),
        max(metrics[policy, opponent]["loss_le_100"] for opponent in ("Random", "Greedy")), policy,
    ))


def action_record(action) -> dict:
    return {"kind": action.kind.name, "tiles": list(action.tiles), "rank_key": list(action.rank_key)}


def failure_trace(policy: str, deal_id: int, evaluated_seat: int, *, schedule=None, opponent_factory=RandomAgent) -> dict:
    """Hidden hands are recorded by the diagnostic logger, never supplied to policies."""
    hands = evaluation_deal(deal_id) if schedule is None else schedule.deal(deal_id)
    env = LexioEnv()
    observation = env.reset(3, hands=hands)
    bots = [POLICIES[policy]() if seat == evaluated_seat else opponent_factory() for seat in range(3)]
    make_rng = agent_rng if schedule is None else schedule.rng
    streams = [make_rng(deal_id, evaluated_seat, seat) for seat in range(3)]
    turns = []
    while True:
        seat = observation.seat
        legal = env.legal_actions()
        action = bots[seat].select_action(observation, legal, streams[seat])
        assert action in legal
        item = {"seat": seat, "chosen": action_record(action)}
        if seat == evaluated_seat:
            item["observation"] = {
                key: value.tolist() if hasattr(value, "tolist") else value
                for key, value in vars(observation).items()
            }
            item["legal_actions"] = [action_record(option) for option in legal]
            item["pass_with_legal_response"] = action.kind == ActionKind.PASS and len(legal) > 1
            # Observe the original counterfactual on this exact observed state.
            item["original_on_same_state"] = action_record(SmartAgent().select_action(observation, legal, streams[seat]))
        turns.append(item)
        result = env.step(action)
        if result.done:
            final = env.true_hands()
            weighted = [weighted_count(hand) for hand in final]
            independently_settled = [sum(weighted) - 3 * count for count in weighted]
            assert independently_settled == list(result.scores)
            return {
                "policy": policy, "deal_id": deal_id, "evaluated_seat": evaluated_seat,
                "initial_hands": [list(hand) for hand in hands], "turns": turns,
                "terminal_hands": [list(hand) for hand in final],
                "remaining_counts": list(map(len, final)), "remaining_twos": [two_count(hand) for hand in final],
                "weighted_counts": weighted, "scores": list(result.scores),
                "evaluated_score": result.scores[evaluated_seat],
            }
        observation = result.observation


def write_comparison(root: Path, rows: list[dict]) -> None:
    with (root / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def development(root: Path) -> dict:
    if (root / "selection.json").exists():
        raise FileExistsError("Development selection already exists")
    metadata = {
        **provenance(), "phase": "development", "development_deals": DEVELOPMENT_DEALS,
        "confirmation_deals": CONFIRMATION_DEALS, "official_deals": DEFAULT_NUM_DEALS,
        "selection_rule": SELECTION_RULE, "ci_method": "D-64 normal CI on deal rotation means; exploratory, no multiplicity adjustment",
        "schedules": {"development": asdict(DEVELOPMENT_SCHEDULE), "confirmation": asdict(CONFIRMATION_SCHEDULE)},
        "policies": {key: {"name": factory().name, "configuration": vars(factory())} for key, factory in POLICIES.items()},
    }
    save_json(root / "experiments.json", metadata)
    # Diagnosis is not used by the selection rule; recreate both known cases for all policies.
    for deal_id, seat in ((1510, 1), (3275, 2)):
        for policy in ("Original", "A", "B", "C"):
            trace = failure_trace(policy, deal_id, seat)
            save_json(root / "traces" / f"deal-{deal_id}-seat-{seat}-{policy}.json", trace)
            if policy == "Original":
                historical = Path("results/spec2-smart-freeze/opponent-3-own-4/smart-v-random")
                expected = next(row for row in load_rows(historical) if int(row["deal_id"]) == deal_id and int(row["seat"]) == seat)
                assert trace["evaluated_score"] == int(expected["score"])
    for policy in ("Random", "Greedy", "Original", "A", "B", "C"):
        for opponent in ("Random", "Greedy"):
            run_match(root, "sanity", policy, opponent, 12, DEVELOPMENT_SCHEDULE)
    rows = []
    for policy in ("Random", "Greedy", "Original", "A", "B", "C"):
        for opponent in ("Random", "Greedy"):
            rows.append(run_match(root, "development", policy, opponent, DEVELOPMENT_DEALS, DEVELOPMENT_SCHEDULE))
            write_comparison(root, rows)
    differences = []
    for policy in ("A", "B", "C"):
        for opponent in ("Random", "Greedy"):
            for reference in ("Original", "Greedy"):
                differences.append({"policy": policy, "opponent": opponent, "reference": reference,
                    **paired(root / "development" / f"{policy}-v-{opponent}", root / "development" / f"{reference}-v-{opponent}")})
    save_json(root / "paired_differences.json", differences)
    selected = choose_candidate(rows, differences)
    selection = {**metadata, "selected": selected, "official_evaluation_performed": False,
                 "reason": "Predeclared eligibility and ranking" if selected else "No candidate passed predeclared development eligibility"}
    save_json(root / "selection.json", selection)
    return selection


def extension(root: Path) -> dict:
    """One authorized additional ablation, after the ABC gate failed; no official data selection."""
    previous = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    if previous["selected"] is not None or (root / "official").exists():
        raise ValueError("Extension requires a failed development selection before final evaluation")
    if (root / "selection_initial.json").exists():
        raise FileExistsError("The single additional candidate has already been attempted")
    save_json(root / "selection_initial.json", previous)
    metadata = {**provenance(), "phase": "development-extension", "development_deals": DEVELOPMENT_DEALS,
                "selection_rule": SELECTION_RULE, "reason": "ABC passed improved-score/tail gates but none established Greedy superiority. D addresses passing with legal responses before the emergency threshold.",
                "additional_candidate": {"name": "SmartD-v1", "rule": "C plus weakest legal fallback whenever Original would pass, even before emergency"}}
    save_json(root / "extension_experiments.json", metadata)
    rows = []
    for policy in ("Random", "Greedy", "Original", "A", "B", "C"):
        for opponent in ("Random", "Greedy"):
            rows.append(summarize(root / "development" / f"{policy}-v-{opponent}", "development", policy, opponent))
    for deal, seat in ((1510, 1), (3275, 2)):
        save_json(root / "traces" / f"deal-{deal}-seat-{seat}-D.json", failure_trace("D", deal, seat))
    # Inspect C's three worst development rows; these do not enter selection separately.
    worst = sorted(load_rows(root / "development" / "C-v-Greedy"), key=lambda row: int(row["score"]))[:3]
    for row in worst:
        for policy in ("C", "D"):
            deal, seat = int(row["deal_id"]), int(row["seat"])
            save_json(root / "development_diagnostics" / f"deal-{deal}-seat-{seat}-{policy}.json",
                      failure_trace(policy, deal, seat, schedule=DEVELOPMENT_SCHEDULE, opponent_factory=GreedyAgent))
    for opponent in ("Random", "Greedy"):
        run_match(root, "sanity", "D", opponent, 12, DEVELOPMENT_SCHEDULE)
        rows.append(run_match(root, "development", "D", opponent, DEVELOPMENT_DEALS, DEVELOPMENT_SCHEDULE))
    write_comparison(root, rows)
    differences = json.loads((root / "paired_differences.json").read_text(encoding="utf-8"))
    for opponent in ("Random", "Greedy"):
        for reference in ("Original", "Greedy"):
            differences.append({"policy": "D", "opponent": opponent, "reference": reference,
                **paired(root / "development" / f"D-v-{opponent}", root / "development" / f"{reference}-v-{opponent}")})
    save_json(root / "paired_differences.json", differences)
    selected = choose_candidate(rows, differences)
    selection = {**previous, **metadata, "selected": selected, "official_evaluation_performed": False,
                 "reason": "Same eligibility and ranking, with one authorized additional candidate" if selected else "No candidate passed development eligibility, including the single extension"}
    save_json(root / "selection.json", selection)
    return selection


def final_validation(root: Path, selection_path: Path) -> dict:
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection["source_fingerprint"] != source_fingerprint():
        raise ValueError("Policy/evaluation sources changed after selection; final evaluation refused")
    selected = selection["selected"]
    if selected not in ("A", "B", "C", "D"):
        raise ValueError("No selected candidate; final evaluation refused")
    if (root / "final_validation.json").exists() or (root / "official").exists():
        raise FileExistsError("Final evaluation already started; no repeated official evaluation")
    report = {**provenance(), "selected": selected, "selection_commit": selection["commit"],
              "official_not_pristine_holdout": True, "results": [], "retuned_after_final": False}
    save_json(root / "final_validation.json", report)
    rows = list(csv.DictReader((root / "comparison.csv").open(encoding="utf-8", newline="")))
    for phase, schedule, deals in (("official", None, DEFAULT_NUM_DEALS), ("confirmation", CONFIRMATION_SCHEDULE, CONFIRMATION_DEALS)):
        matches = [("Random", "Random"), ("Greedy", "Random"), (selected, "Random"), (selected, "Greedy"), ("Greedy", selected)]
        measured = []
        for policy, opponent in matches:
            result = run_match(root, phase, policy, opponent, deals, schedule)
            measured.append(result)
            rows.append(result)
            report["results"].append(result)
            write_comparison(root, rows)
            save_json(root / "final_validation.json", report)
        random, greedy, smart_random, smart_greedy, reverse = measured
        report[f"{phase}_criteria"] = {
            "random_sanity": smart_random["mean_score"] > random["mean_score"] and greedy["mean_score"] > random["mean_score"],
            "smart_v_greedy_lower95_positive": smart_greedy["ci_low"] > 0,
            "both_seat_compositions_recorded": True,
        }
        report[f"{phase}_passed"] = all(report[f"{phase}_criteria"].values())
        save_json(root / "final_validation.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("development", "extension", "final"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/spec2-smart-improvement"))
    parser.add_argument("--selection", type=Path, default=Path("experiments/smart-selected.json"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "development":
        result = development(args.output_dir)
    elif args.phase == "extension":
        result = extension(args.output_dir)
    else:
        result = final_validation(args.output_dir, args.selection)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
