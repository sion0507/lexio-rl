"""Input ablation (D-113 method) on an X2-V2a Oracle final checkpoint; reuses scripts/oracle_input_ablation.py from branch 56."""
import json, runpy, sys, time
from pathlib import Path
import torch
from lexio_rl.agents import SmartAgent
from lexio_rl.evaluation import evaluate
from lexio_rl.experiments.environment_info import git_state

run, mode = sys.argv[1], sys.argv[2]  # X2-V2a run id, original | zero | fake. Run from the main folder; needs the #56 worktree at ../Lexio_rl-56.
root = Path.cwd()
script = runpy.run_path(str(root.parent / "Lexio_rl-56" / "scripts" / "oracle_input_ablation.py"))
torch.set_num_threads(2)
model = script["load_model"](root / f"checkpoints/{run}/final", torch.device("cuda"))
out = root / "results/x2-v2a/oracle-input-ablation" / run / mode
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_name(mode + ".partial")
t = time.time()
(m,) = evaluate(script["make_agent_factory"](model, mode), [SmartAgent], tmp, num_players=3, num_deals=3334)
(tmp / "meta.json").write_text(json.dumps({"run": run, "checkpoint": "final", "mode": mode,
    "opponent": "Smart", "num_deals": 3334, "device": "cuda (MPS)", "script": "Lexio_rl-56 scripts/oracle_input_ablation.py",
    "script_git": git_state(root.parent / "Lexio_rl-56"), "runner_git": git_state(root)}, indent=2) + "\n")
tmp.rename(out)
print(run, mode, round(m.mean_score, 4), f"{time.time()-t:.0f}s", flush=True)
