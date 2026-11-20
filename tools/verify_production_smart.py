"""Replay archived official/confirmation evidence with production SmartD-v1."""

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from frozen_reference import validated_d
from lexio_rl import LexioEnv
from lexio_rl.agents import GreedyAgent, RandomAgent, SmartAgent
from lexio_rl.evaluation import CONFIRMATION_SCHEDULE, agent_rng, evaluation_deal


def verify(report_path: Path) -> dict:
    report = {"policy": "SmartD-v1", "entrypoint": "lexio_rl.agents.SmartAgent",
              "rounds_verified": 0, "smart_decisions_verified": 0, "matchups": []}
    for phase, schedule in (("official", None), ("confirmation", CONFIRMATION_SCHEDULE)):
        for policy, opponent in (("D", "Random"), ("D", "Greedy"), ("Greedy", "D")):
            path = ROOT / "results/spec2-smart-improvement" / phase / f"{policy}-v-{opponent}" / "eval_deals.csv.gz"
            with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
                rows = list(csv.DictReader(source))
            for row in rows:
                deal, rotation = int(row["deal_id"]), int(row["seat"])
                hands = evaluation_deal(deal) if schedule is None else schedule.deal(deal)
                make_rng = agent_rng if schedule is None else schedule.rng
                streams = [make_rng(deal, rotation, seat) for seat in range(3)]
                factories = {"D": SmartAgent, "Random": RandomAgent, "Greedy": GreedyAgent}
                bots = [factories[policy if seat == rotation else opponent]() for seat in range(3)]
                historical = validated_d()
                env = LexioEnv()
                observation = env.reset(3, hands=hands)
                decisions = 0
                while True:
                    seat = observation.seat
                    legal = env.legal_actions()
                    before = streams[seat].getstate()
                    action = bots[seat].select_action(observation, legal, streams[seat])
                    if isinstance(bots[seat], SmartAgent):
                        clone_rng = Random()
                        clone_rng.setstate(before)
                        expected = historical.select_action(observation, legal, clone_rng)
                        assert (int(action.kind), action.tiles, action.rank_key) == (
                            int(expected.kind), expected.tiles, expected.rank_key
                        ), (phase, deal, rotation, seat)
                        assert streams[seat].getstate() == clone_rng.getstate()
                        report["smart_decisions_verified"] += 1
                    if seat == rotation:
                        decisions += 1
                    result = env.step(action)
                    if result.done:
                        score = result.scores[rotation]
                        rank = 1 + sum(other > score for other in result.scores)
                        assert (score, rank, decisions) == (
                            int(row["score"]), int(row["rank"]), int(row["decision_count"])
                        ), (phase, deal, rotation)
                        break
                    observation = result.observation
                report["rounds_verified"] += 1
            report["matchups"].append({"phase": phase, "policy": policy, "opponent": opponent, "rounds": len(rows)})
            print(json.dumps(report["matchups"][-1]), flush=True)
    assert report["rounds_verified"] == 39006
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("runs/smart-freeze-verification.json"))
    print(json.dumps(verify(parser.parse_args().report), indent=2), flush=True)
