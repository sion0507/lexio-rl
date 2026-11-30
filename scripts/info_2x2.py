"""Same opponent-hand information, two ways to use it (#66, D-138).

2 x 2 per seed s (Smart opponents, official evaluation deals 0..D-1 x every seat, harness RNG streams):

- D0 direct, no hands:  B0 policy `S1-PPO-ppo-ent005-main-s<s>` argmax
- D1 direct, hands:     Oracle policy `S2-Oracle-s2-oracle-s<s>` argmax, actual opponent hands as input
- S0 search, no hands:  per decision, each legal action is tried in K worlds whose opponent hands are the
                        unseen tiles dealt uniformly at the actual counts; S1 uses the actual hands in all K worlds.
- S1 search, hands
  Both search cells: after the action every seat plays B0 s **sampling** to the round end (one rollout per world),
  value = mean final score, highest value wins (ties: first legal action). Same K, same rollout policy, same
  per-(decision, world, action) rollout random streams, so the two cells differ only in the opponent hands.

    uv run --locked python scripts/info_2x2.py run --cell S0 --seed 200 [--deals 1000] [--jobs 14] [--device cuda]
    uv run --locked python scripts/info_2x2.py summary

Rows: results/x66-info-2x2/<cell>-s<seed>/deals.csv (deal, seat, score). Finished deals are skipped on rerun.
"""

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "x66-info-2x2"
CELLS = ("D0", "D1", "S0", "S1")
WORLDS = 16
FIELDS = ("deal_id", "seat", "score", "seconds")


def b0_run(seed):
    return f"S1-PPO-ppo-ent005-main-s{seed}"


def oracle_run(seed):
    return f"S2-Oracle-s2-oracle-s{seed}"


def load_policy(run_id, device):
    """(model, PPOArgmaxAgent) from a final PPO checkpoint, with its saved input path (Oracle: actual hands)."""
    import torch

    from lexio_rl.training.ppo import PPOArgmaxAgent, _build_model, _load_snapshot, _saved_encoder

    snapshot = _load_snapshot(ROOT / "checkpoints" / run_id / "final")
    model = _build_model(snapshot["options"])
    model.load_state_dict(snapshot["model"])
    model = model.to(device).eval().requires_grad_(False)
    return model, PPOArgmaxAgent(model, _saved_encoder(snapshot, torch.device(device)))


def redeal(seat, true_hands, rng, starting_player):
    """Opponents' tiles pooled and dealt back uniformly at each opponent's count; an unplayed cloud 3 stays
    with the seat that started (public). Same as the rollout diagnostic (#57)."""
    from lexio_rl._tiles import CLOUD_THREE

    pool = sorted(t for other, hand in enumerate(true_hands) if other != seat for t in hand)
    fixed = CLOUD_THREE in pool and starting_player != seat
    if fixed:
        pool.remove(CLOUD_THREE)
    rng.shuffle(pool)
    hands, start = [], 0
    for other, hand in enumerate(true_hands):
        if other == seat:
            hands.append(tuple(hand))
            continue
        take = len(hand) - (fixed and other == starting_player)
        drawn = pool[start:start + take] + ([CLOUD_THREE] if fixed and other == starting_player else [])
        hands.append(tuple(sorted(drawn)))
        start += take
    return tuple(hands)


def rollout_values(model, public_history, worlds, seat, legal_actions, rollout_seed):
    """Mean final score of `seat` after each legal action; every seat then samples from B0 to the end.

    Game (world k, action a) draws from its own Random(f"{rollout_seed}/{k}/{a}"), so S0 and S1 use the same
    random numbers for the same (decision, k, a) and differ only in the hands.
    """
    import torch

    from lexio_rl.environment import LexioEnv
    from lexio_rl.training.network import encode_action, encode_observation
    from lexio_rl.training.ppo import legal_logits_and_values

    totals = [0.0] * len(legal_actions)
    games = []                                     # [env, observation, action index, rng]
    for k, hands in enumerate(worlds):
        base = LexioEnv.from_sample(public_history, hands)
        for index, action in enumerate(legal_actions):
            env = base.clone()
            result = env.step(action)
            if result.done:
                totals[index] += result.scores[seat]
            else:
                games.append([env, result.observation, index, Random(f"{rollout_seed}/{k}/{index}")])
    with torch.inference_mode():
        while games:
            legal_sets = [game[0].legal_actions() for game in games]
            logits, _, _ = legal_logits_and_values(
                model, [encode_observation(game[1]) for game in games],
                [[encode_action(a) for a in legal] for legal in legal_sets])
            probabilities = torch.softmax(logits.double(), dim=1).cpu().tolist()   # padded entries are -inf → 0
            running = []
            for game, legal, row in zip(games, legal_sets, probabilities):
                choice = game[3].choices(range(len(legal)), weights=row[:len(legal)])[0]
                result = game[0].step(legal[choice])
                if result.done:
                    totals[game[2]] += result.scores[seat]
                else:
                    game[1] = result.observation
                    running.append(game)
            games = running
    return [total / len(worlds) for total in totals]


class SearchAgent:
    wants_public_history = True
    privileged = True          # S0 uses the actual hands only for the opponents' counts and the unseen pool

    def __init__(self, model, informed, worlds=WORLDS):
        self.model, self.informed, self.worlds = model, informed, worlds

    def select_action(self, observation, legal_actions, rng, *, public_history=None, true_hands=None):
        if len(legal_actions) == 1:
            return legal_actions[0]
        world_seed, rollout_seed = rng.getrandbits(64), rng.getrandbits(64)   # both cells draw both
        if self.informed:
            worlds = [tuple(tuple(h) for h in true_hands)] * self.worlds
        else:
            draw = Random(world_seed)
            worlds = [redeal(observation.seat, true_hands, draw, public_history.starting_player)
                      for _ in range(self.worlds)]
        values = rollout_values(self.model, public_history, worlds, observation.seat, legal_actions, rollout_seed)
        return legal_actions[max(range(len(values)), key=values.__getitem__)]


def play_round(agent, deal_id, rotation, num_players=3):
    """One round exactly as evaluation._matchup plays it; returns my score."""
    from lexio_rl.agents import SmartAgent
    from lexio_rl.environment import LexioEnv
    from lexio_rl.evaluation import _context_keys, _decision_context, agent_rng, evaluation_deal

    agents = [agent if seat == rotation else SmartAgent() for seat in range(num_players)]
    streams = [agent_rng(deal_id, rotation, seat, num_players) for seat in range(num_players)]
    access = [_context_keys(a) for a in agents]
    env = LexioEnv()
    observation = env.reset(num_players, hands=evaluation_deal(deal_id, num_players))
    while True:
        seat, legal = observation.seat, env.legal_actions()
        action = agents[seat].select_action(observation, legal, streams[seat], **_decision_context(env, *access[seat]))
        if action not in legal:
            raise ValueError(f"illegal action (deal={deal_id}, rotation={rotation}, seat={seat})")
        result = env.step(action)
        if result.done:
            return result.scores[rotation]
        observation = result.observation


_AGENTS = {}


def make_agent(cell, seed, device):
    key = (cell, seed, device)
    if key not in _AGENTS:
        if cell == "D1":
            _AGENTS[key] = load_policy(oracle_run(seed), device)[1]
        else:
            model, agent = load_policy(b0_run(seed), device)
            _AGENTS[key] = agent if cell == "D0" else SearchAgent(model, informed=cell == "S1")
    return _AGENTS[key]


def job(args):
    cell, seed, deal_id, device = args
    import torch

    torch.set_num_threads(1)
    agent = make_agent(cell, seed, device)
    rows = []
    for rotation in range(3):
        start = time.perf_counter()
        rows.append({"deal_id": deal_id, "seat": rotation, "score": play_round(agent, deal_id, rotation),
                     "seconds": f"{time.perf_counter() - start:.2f}"})
    return rows


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def run(args):
    out = OUT / f"{args.cell}-s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "deals.csv"
    done = {int(r["deal_id"]) for r in read_rows(path)}
    todo = [d for d in range(args.deals) if d not in done]
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as file, \
            ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        if new:
            writer.writeheader()
        futures = [pool.submit(job, (args.cell, args.seed, d, args.device)) for d in todo]
        for count, future in enumerate(as_completed(futures), 1):
            writer.writerows(future.result())   # a failure stops the run; finished deals stay
            file.flush()
            if count % 50 == 0:
                print(f"{args.cell}-s{args.seed}: {len(done) + count}/{args.deals}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    go = sub.add_parser("run")
    go.add_argument("--cell", choices=CELLS, required=True)
    go.add_argument("--seed", type=int, required=True)
    go.add_argument("--deals", type=int, default=1000)
    go.add_argument("--jobs", type=int, default=14)
    go.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
