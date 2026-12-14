#!/usr/bin/env python3
"""Run the small, exploratory CartPole adaptation pilot; never overwrite runs."""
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
    "cartpole_adaptations_pilot_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
destination.mkdir(parents=True, exist_ok=False)
conditions = [
    ("L-S-IZH", "loyola_signed_current", "izhikevich"),
    ("L-S-LIF", "loyola_signed_current", "lif_paper"),
    ("L-1-IZH", "loyola_large_single_spike", "izhikevich"),
    ("L-1-LIF", "loyola_large_single_spike", "lif_paper"),
    ("L-M-IZH", "loyola_large_multi_spike", "izhikevich"),
    ("L-M-LIF", "loyola_large_multi_spike", "lif_paper"),
    ("S-B-IZH", "schuman_binning_spike_train", "izhikevich"),
    ("S-B-LIF", "schuman_binning_spike_train", "lif_paper"),
]
seeds = (1337, 1338, 1339)
common = ["--number_threads", "1", "--rl_environment", "cartpole", "--rl_episodes", "3",
          "--rl_max_steps", "500", "--rl_t_sim", "50", "--rl_action_decoder", "loyola_spike_count",
          "--rl_seed_hidden_nodes", "4", "--rl_local_search", "none", "--number_islands", "2",
          "--island_size", "2", "--max_genomes", "20", "--num_mutations", "2",
          "--rl_write_neuron_trace", "false", "--std_message_level", "ERROR", "--file_message_level", "ERROR"]
normalization = ["--rl_observation_min", "-2.4", "-10", "-0.20944", "-10",
                 "--rl_observation_max", "2.4", "10", "0.20944", "10"]
large = ["--rl_large_mean", *(["0.5"] * 4), "--rl_large_stddev", *(["0.2"] * 4),
         "--rl_large_half_width", *(["0.1"] * 4), "--rl_outputs_per_action", "10"]
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
manifest = {"purpose": "exploratory adaptation pilot; not a paper reproduction",
            "revision": revision, "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "git_status": subprocess.check_output(["git", "status", "--short"], cwd=root, text=True),
            "seeds": seeds, "conditions": conditions, "common_args": common,
            "normalization": normalization, "large_args": large, "runs": []}
(destination / "tracked_changes.diff").write_bytes(subprocess.check_output(["git", "diff", "--binary"], cwd=root))
manifest["untracked_coding_sha256"] = {
    str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in [root / "exact_rl_tools/snn_coding.cxx", root / "exact_rl_tools/snn_coding.hxx"]
}
(destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print("Pilot output:", destination, flush=True)
for label, encoding, model in conditions:
    for seed in seeds:
        run_dir = destination / label / str(seed)
        run_dir.mkdir(parents=True)
        args = [str(binary), *common, "--rl_input_encoding", encoding, "--possible_node_types", model,
                "--rl_seed", str(seed), "--rl_evolution_seed", str(seed), "--output_directory", str(run_dir)]
        if encoding != "loyola_signed_current":
            args += normalization
        if encoding.startswith("loyola_large_"):
            args += large
        if encoding == "schuman_binning_spike_train":
            args += ["--rl_encoding_bins", "5", "--rl_encoding_max_spikes", "5"]
        start = time.monotonic()
        with (run_dir / "console.log").open("w") as output:
            completed = subprocess.run(args, cwd=root, stdout=output, stderr=subprocess.STDOUT)
        run = {"condition": label, "seed": seed, "args": args, "returncode": completed.returncode,
               "elapsed_seconds": time.monotonic() - start, "directory": str(run_dir)}
        log = run_dir / "rl_fitness_log.csv"
        if log.exists():
            with log.open(newline="") as f:
                rows = list(csv.DictReader(f))
            run["evaluated_candidates"] = len(rows)
            if rows:
                best = max(rows, key=lambda row: float(row["avg_reward"]))
                run["best_training_avg_reward"] = float(best["avg_reward"])
                run["best_generation_id"] = int(best["generation_id"])
                run["steps_total"] = sum(int(row["steps_total"]) for row in rows)
        run["completed"] = (run_dir / "completed").exists()
        manifest["runs"].append(run)
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(label, seed, "candidates", run.get("evaluated_candidates"), "best", run.get("best_training_avg_reward"),
              "seconds", round(run["elapsed_seconds"], 2), "exit", completed.returncode, flush=True)
        if completed.returncode != 0 or not run["completed"] or run.get("evaluated_candidates") != 20:
            raise SystemExit("Pilot stopped after failed or incomplete run: " + str(run_dir))
print("Pilot complete", flush=True)
