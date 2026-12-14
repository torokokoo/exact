#!/usr/bin/env python3
"""Equal-budget initialization experiment for the tied CartPole adaptations."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
binary = root / "build_rl/multithreaded/snn_rl_mt"
out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else root / "test_output" / (
    "cartpole_initialization_search_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
out.mkdir(parents=True, exist_ok=False)
conditions = [("L-1-IZH", "loyola_large_single_spike", "izhikevich"),
              ("L-1-LIF", "loyola_large_single_spike", "lif_paper"),
              ("L-M-IZH", "loyola_large_multi_spike", "izhikevich"),
              ("L-M-LIF", "loyola_large_multi_spike", "lif_paper"),
              ("S-B-IZH", "schuman_binning_spike_train", "izhikevich"),
              ("S-B-LIF", "schuman_binning_spike_train", "lif_paper")]
methods = ["xavier", "random", "kaiming"]
seeds = [4001, 4011, 4021]
common = ["--number_threads", "1", "--rl_environment", "cartpole", "--rl_episodes", "3", "--rl_max_steps", "500",
          "--rl_t_sim", "50", "--rl_action_decoder", "loyola_spike_count", "--rl_local_search", "none",
          "--number_islands", "2", "--island_size", "2", "--max_genomes", "20", "--rl_seed_hidden_nodes", "4",
          "--num_mutations", "1", "--weight_inheritance", "lamarckian", "--mutated_component_weight", "lamarckian",
          "--rl_write_neuron_trace", "false", "--std_message_level", "ERROR", "--file_message_level", "ERROR",
          "--rl_observation_min", "-2.4", "-10", "-0.20944", "-10",
          "--rl_observation_max", "2.4", "10", "0.20944", "10"]
large = ["--rl_large_mean", *(["0.5"] * 4), "--rl_large_stddev", *(["0.2"] * 4),
         "--rl_large_half_width", *(["0.1"] * 4), "--rl_outputs_per_action", "10"]
manifest = {"purpose": "equal-budget exploratory initialization comparison; not a reproduction",
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "git_status": subprocess.check_output(["git", "status", "--short"], cwd=root, text=True),
            "conditions": conditions, "methods": methods, "training_seeds": seeds, "common": common,
            "reserved_final_episode_seeds": "900000-900099 (not used)", "large": large, "runs": []}
(out / "tracked_changes.diff").write_bytes(subprocess.check_output(["git", "diff", "--binary"], cwd=root))
manifest["untracked_coding_sha256"] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in [root / "exact_rl_tools/snn_coding.cxx", root / "exact_rl_tools/snn_coding.hxx"]}
print("Output:", out, flush=True)
for label, encoding, model in conditions:
    for method in methods:
        for seed in seeds:
            directory = out / label / method / str(seed)
            directory.mkdir(parents=True)
            args = [str(binary), *common, "--rl_input_encoding", encoding, "--possible_node_types", model,
                    "--weight_initialize", method, "--rl_seed", str(seed), "--rl_evolution_seed", str(seed),
                    "--output_directory", str(directory)]
            if encoding.startswith("loyola_large_"):
                args += large
            if encoding == "schuman_binning_spike_train":
                args += ["--rl_encoding_bins", "5", "--rl_encoding_max_spikes", "5"]
            start = time.monotonic()
            with (directory / "console.log").open("w") as log:
                proc = subprocess.run(args, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            run = {"condition": label, "method": method, "seed": seed, "args": args,
                   "directory": str(directory), "returncode": proc.returncode,
                   "elapsed_seconds": time.monotonic() - start, "completed": (directory / "completed").exists()}
            file = directory / "rl_fitness_log.csv"
            if file.exists():
                with file.open(newline="") as f:
                    rows = list(csv.DictReader(f))
                run["evaluated_candidates"] = len(rows)
                if rows:
                    run["best_training_avg_reward"] = max(float(row["avg_reward"]) for row in rows)
            trace = directory / "best_episode_trace.csv"
            if trace.exists():
                with trace.open(newline="") as f:
                    episode = list(csv.DictReader(f))
                run["trace_steps"] = len(episode)
                run["trace_ties"] = sum(float(row["raw_action_0"]) == float(row["raw_action_1"]) for row in episode)
                run["trace_silent"] = sum(float(row["raw_action_0"]) == 0 and float(row["raw_action_1"]) == 0
                                          for row in episode)
            manifest["runs"].append(run)
            (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            if proc.returncode or not run["completed"] or run.get("evaluated_candidates") != 20:
                raise SystemExit("Failed or incomplete: " + str(directory))
        subset = [r for r in manifest["runs"] if (r["condition"], r["method"]) == (label, method)]
        print(label, method, "mean", round(statistics.mean(r["best_training_avg_reward"] for r in subset), 2),
              "ties", sum(r["trace_ties"] for r in subset), "/", sum(r["trace_steps"] for r in subset), flush=True)
summary = []
for label, _, _ in conditions:
    choices = []
    for method in methods:
        subset = [r for r in manifest["runs"] if (r["condition"], r["method"]) == (label, method)]
        choices.append({"method": method, "mean_training_champion": statistics.mean(r["best_training_avg_reward"] for r in subset),
                        "trace_ties": sum(r["trace_ties"] for r in subset), "trace_steps": sum(r["trace_steps"] for r in subset),
                        "trace_silent": sum(r["trace_silent"] for r in subset)})
    summary.append({"condition": label, "methods": choices})
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("Complete; reserved final seeds not used.", flush=True)
