#!/usr/bin/env python3
"""Explore weight scale and direct connections for signed-small CartPole adaptations."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
binary = root / "build_rl/multithreaded/snn_rl_mt"
if not binary.is_file():
    raise SystemExit("Build build_rl/multithreaded/snn_rl_mt first")
destination = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else root / "test_output" / (
    "cartpole_scale_topology_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
destination.mkdir(parents=True, exist_ok=False)
common = ["--number_threads", "1", "--rl_environment", "cartpole", "--rl_episodes", "3",
          "--rl_max_steps", "500", "--rl_t_sim", "50", "--rl_action_decoder", "loyola_spike_count",
          "--rl_input_encoding", "loyola_signed_current", "--rl_seed_hidden_nodes", "4",
          "--rl_local_search", "none", "--number_islands", "2", "--island_size", "2",
          "--max_genomes", "20", "--num_mutations", "2", "--rl_paper_edge_weight_bound", "100",
          "--rl_write_neuron_trace", "false", "--std_message_level", "ERROR", "--file_message_level", "ERROR"]
manifest = {"purpose": "exploratory factorial: signed-small adaptation, not reproduction",
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "git_status": subprocess.check_output(["git", "status", "--short"], cwd=root, text=True),
            "common_args": common, "seeds": [1337, 1338, 1339], "runs": []}
(destination / "tracked_changes.diff").write_bytes(subprocess.check_output(["git", "diff", "--binary"], cwd=root))
manifest["untracked_coding_sha256"] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in [root / "exact_rl_tools/snn_coding.cxx",
                                                  root / "exact_rl_tools/snn_coding.hxx"]}
print("Output:", destination, flush=True)
for model in ("izhikevich", "lif_paper"):
    for scale in (1, 20):
        for direct in (False, True):
            for seed in manifest["seeds"]:
                run_dir = destination / model / f"scale_{scale}_direct_{int(direct)}" / str(seed)
                run_dir.mkdir(parents=True)
                args = [str(binary), *common, "--possible_node_types", model, "--rl_seed", str(seed),
                        "--rl_evolution_seed", str(seed), "--rl_paper_edge_weight_scale", str(scale),
                        "--rl_paper_direct_input_output", "true" if direct else "false",
                        "--output_directory", str(run_dir)]
                start = time.monotonic()
                with (run_dir / "console.log").open("w") as f:
                    result = subprocess.run(args, cwd=root, stdout=f, stderr=subprocess.STDOUT)
                run = {"model": model, "scale": scale, "direct": direct, "seed": seed, "args": args,
                       "directory": str(run_dir), "returncode": result.returncode,
                       "elapsed_seconds": time.monotonic() - start, "completed": (run_dir / "completed").exists()}
                with (run_dir / "rl_fitness_log.csv").open(newline="") as f:
                    rows = list(csv.DictReader(f))
                run["evaluated_candidates"] = len(rows)
                if rows:
                    run["best_training_avg_reward"] = max(float(row["avg_reward"]) for row in rows)
                    run["steps_total"] = sum(int(row["steps_total"]) for row in rows)
                trace = run_dir / "best_episode_trace.csv"
                if trace.exists():
                    with trace.open(newline="") as f:
                        episode = list(csv.DictReader(f))
                    run["trace_steps"] = len(episode)
                    run["trace_ties"] = sum(float(row["raw_action_0"]) == float(row["raw_action_1"]) for row in episode)
                    run["trace_silent"] = sum(float(row["raw_action_0"]) == 0 and float(row["raw_action_1"]) == 0
                                              for row in episode)
                manifest["runs"].append(run)
                (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
                print(model, scale, direct, seed, "best", run.get("best_training_avg_reward"),
                      "ties", run.get("trace_ties"), "/", run.get("trace_steps"), flush=True)
                if result.returncode != 0 or not run["completed"] or len(rows) != 20:
                    raise SystemExit("Failed or incomplete run: " + str(run_dir))
print("Pilot complete", flush=True)
