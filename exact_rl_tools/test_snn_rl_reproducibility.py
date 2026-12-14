#!/usr/bin/env python3
"""Exercise candidate limits and single-worker reproducibility in snn_rl_mt."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

binary = Path(sys.argv[1]).resolve()
common = [
    "--rl_environment", "cartpole", "--rl_episodes", "1", "--rl_max_steps", "15",
    "--rl_t_sim", "5", "--rl_input_encoding", "loyola_signed_current",
    "--rl_action_decoder", "loyola_spike_count", "--rl_seed", "1337",
    "--rl_seed_hidden_nodes", "2", "--rl_local_search", "none", "--number_islands", "2",
    "--island_size", "2", "--num_mutations", "2",
    "--rl_write_trace", "false", "--rl_write_neuron_trace", "false",
    "--std_message_level", "ERROR", "--file_message_level", "ERROR",
]
columns = ["generation_id", "avg_reward", "fitness", "enabled_nodes", "enabled_edges",
           "enabled_recurrent_edges", "inserted"]
with tempfile.TemporaryDirectory() as tmp:
    def run(name, threads, budget, seed, model="izhikevich"):
        output = Path(tmp) / name
        subprocess.run([str(binary), *common, "--number_threads", str(threads),
                        "--max_genomes", str(budget), "--rl_evolution_seed", str(seed),
                        "--possible_node_types", model,
                        "--output_directory", str(output)], check=True, timeout=120,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with (output / "rl_fitness_log.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == budget, (name, len(rows), budget)
        assert (output / "completed").exists()
        assert list(output.glob("global_best_genome_*.bin"))
        assert f"evolution_seed={seed}\n" in (output / "snn_coding_config.txt").read_text()
        champion = next(output.glob("global_best_genome_*.txt")).read_text()
        return [[row[column] for column in columns] for row in rows], champion

    first = run("one", 1, 20, 777)
    assert first == run("repeat", 1, 20, 777), "single-worker run is not reproducible"
    assert first != run("other_seed", 1, 20, 778), "evolution seed had no observable effect"
    run("parallel", 4, 20, 777)
    run("small_budget", 4, 2, 777)
    assert run("lif", 1, 20, 777, "lif_paper") == run("lif_repeat", 1, 20, 777, "lif_paper")
print("Candidate budgets and single-worker reproducibility passed")
