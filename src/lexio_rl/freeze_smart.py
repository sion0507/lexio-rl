"""Run the predeclared Spec 2 Smart freeze gate; never change rules to pass it."""

import argparse
import csv
import gzip
import json
from functools import partial
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from .agents import GreedyAgent, RandomAgent
from ._legacy_agents import SmartAgent
from .environment import LexioEnv
from .evaluation import DEFAULT_NUM_DEALS, agent_rng, evaluate, evaluation_deal


def deal_confidence_interval(folder: Path) -> dict[str, float | int]:
    """95% normal CI of independent deal means, not correlated rotation rows."""
    groups: dict[int, list[int]] = {}
    with gzip.open(folder / "eval_deals.csv.gz", "rt", encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            groups.setdefault(int(row["deal_id"]), []).append(int(row["score"]))
    if len(groups) < 2 or any(len(scores) != 3 for scores in groups.values()):
        raise ValueError("Expected at least two complete three-seat evaluation deals")
    values = [mean(scores) for scores in groups.values()]
    center = mean(values)
    margin = 1.959963984540054 * stdev(values) / sqrt(len(values))
    return {"deals": len(values), "mean": center, "ci_low": center - margin, "ci_high": center + margin}


def smart_trace(deal_ids: tuple[int, ...], opponent_threshold: int, own_threshold: int) -> list[dict]:
    """Record all moves of fixed-deal Smart self-play for the frozen regression fixture."""
    traces = []
    for deal_id in deal_ids:
        env = LexioEnv()
        observation = env.reset(3, hands=evaluation_deal(deal_id))
        bots = [SmartAgent(opponent_threshold, own_threshold) for _ in range(3)]
        streams = [agent_rng(deal_id, 0, seat) for seat in range(3)]
        moves = []
        while True:
            seat = observation.seat
            action = bots[seat].select_action(observation, env.legal_actions(), streams[seat])
            moves.append({"seat": seat, "kind": int(action.kind), "tiles": list(action.tiles)})
            result = env.step(action)
            if result.done:
                traces.append({"deal_id": deal_id, "moves": moves, "scores": list(result.scores)})
                break
            observation = result.observation
    return traces


def run_freeze(output_dir: Path, num_deals: int = DEFAULT_NUM_DEALS) -> dict:
    """Save all attempted matchups and report failure without freezing if any gate fails."""
    if num_deals < 2:
        raise ValueError("Need at least two deals for the confidence interval")
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "num_deals": num_deals, "rounds_per_matchup": 3 * num_deals,
        "ci_method": "deal rotation means; mean +/- 1.959963984540054 * sample_sd / sqrt(deals)",
        "frozen": False, "attempts": [],
    }

    def save():
        (output_dir / "validation.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    baseline = evaluate(RandomAgent, [RandomAgent], output_dir / "random-v-random", num_deals=num_deals)[0]
    greedy = evaluate(GreedyAgent, [RandomAgent], output_dir / "greedy-v-random", num_deals=num_deals)[0]
    report["random_mean"] = baseline.mean_score
    report["greedy_random_mean"] = greedy.mean_score
    save()
    if greedy.mean_score <= baseline.mean_score:
        report["failure"] = "Greedy did not beat the Random baseline; stop and investigate"
        save()
        return report

    # Default first, then lexicographic product in the issue's listed order.
    candidates = [(3, 4)] + [(other, own) for other in (2, 3, 4) for own in (3, 4, 5) if (other, own) != (3, 4)]
    for other, own in candidates:
        label = f"opponent-{other}-own-{own}"
        print(f"Evaluating {label}", flush=True)
        smart_factory = partial(SmartAgent, other, own)
        root = output_dir / label
        smart_random = evaluate(smart_factory, [RandomAgent], root / "smart-v-random", num_deals=num_deals)[0]
        if smart_random.mean_score <= baseline.mean_score:
            report["attempts"].append({"opponent_threshold": other, "own_threshold": own, "smart_random_mean": smart_random.mean_score})
            report["failure"] = "Smart did not beat the Random baseline; stop and investigate"
            save()
            return report
        evaluate(smart_factory, [GreedyAgent], root / "smart-v-greedy", num_deals=num_deals)
        evaluate(GreedyAgent, [smart_factory], root / "greedy-v-smart", num_deals=num_deals)
        interval = deal_confidence_interval(root / "smart-v-greedy")
        attempt = {"opponent_threshold": other, "own_threshold": own, "smart_random_mean": smart_random.mean_score, **interval}
        report["attempts"].append(attempt)
        print(json.dumps(attempt), flush=True)
        save()
        if interval["ci_low"] > 0:
            report["selected"] = {"opponent_threshold": other, "own_threshold": own}
            # Small smoke runs must never claim to establish the full evaluation gate.
            report["frozen"] = num_deals == DEFAULT_NUM_DEALS
            fixture = {
                **report["selected"], "traces": smart_trace((0, 1, 17), other, own),
            }
            (output_dir / "smart_trace.json").write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
            save()
            return report
    report["failure"] = "All predeclared threshold candidates failed; report and stop"
    save()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-deals", type=int, default=DEFAULT_NUM_DEALS)
    args = parser.parse_args()
    report = run_freeze(args.output_dir, args.num_deals)
    print(json.dumps(report, indent=2), flush=True)
    if "failure" in report:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
