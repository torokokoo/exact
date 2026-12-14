#!/usr/bin/env python3
"""Verify saved champions against training, then evaluate on reserved episodes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
pilot = Path(sys.argv[1]).resolve()
binary = root / "build_rl/exact_rl_tools/evaluate_cartpole_small"
manifest = json.loads((pilot / "manifest.json").read_text())
output = pilot / "holdout.json"
if output.exists():
    raise SystemExit("Refusing to overwrite " + str(output))
records = []
for run in manifest["runs"]:
    directory = Path(run["directory"])
    champions = list(directory.glob("global_best_genome_*.bin"))
    if len(champions) != 1:
        raise RuntimeError(f"Expected one final champion in {directory}, found {len(champions)}")
    config = dict(line.split("=", 1) for line in (directory / "snn_coding_config.txt").read_text().splitlines())
    weights = config["signed_input_weights"].split()
    if len(weights) != 4:
        raise RuntimeError("Invalid stored input weights")

    def evaluate(seed, episodes):
        result = subprocess.check_output([str(binary), str(champions[0]), str(seed), str(episodes), *weights], text=True)
        average, best, worst, steps = result.strip().split(",")
        return {"seed": seed, "episodes": episodes, "average": float(average), "best": float(best),
                "worst": float(worst), "total_steps": int(steps)}

    replay = evaluate(run["seed"], 3)
    if abs(replay["average"] - run["best_training_avg_reward"]) > 0.001:
        raise RuntimeError(f"Champion replay differs from training log: {directory}: {replay}")
    holdout = evaluate(200000, 100)
    records.append({"model": run["model"], "scale": run["scale"], "direct": run["direct"],
                    "training_seed": run["seed"], "champion": str(champions[0]),
                    "input_weights": weights, "training_replay": replay, "holdout": holdout})
    output.write_text(json.dumps({"evaluator_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                                  "runs": records}, indent=2) + "\n")
    print(run["model"], run["scale"], run["direct"], run["seed"],
          "train", round(replay["average"], 2), "holdout", round(holdout["average"], 2), flush=True)
