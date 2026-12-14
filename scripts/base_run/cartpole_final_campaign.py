#!/usr/bin/env python3
"""Run frozen CartPole final campaign with isolated, single-worker evolution runs."""
import concurrent.futures
import csv
from datetime import datetime
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
binary = root / "build_rl/multithreaded/snn_rl_mt"
evaluator = root / "build_rl/exact_rl_tools/evaluate_cartpole_coding"
source = root / "test_output/cartpole_bounded_search_20261214_000858"
output = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else root / "test_output" / (
    "cartpole_final_campaign_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
if workers < 1:
    raise SystemExit("Workers must be positive")
output.mkdir(parents=True, exist_ok=False)
old = json.loads((source / "manifest.json").read_text())
selection = {x["condition"]: x["selected"] for x in json.loads((source / "selection.json").read_text())}
manifest = {"purpose": "final CartPole comparison of EXACT adaptations; no claim of reproduction",
            "training_replicates_per_condition": 31, "candidate_budget": 2500,
            "episodes_per_candidate": 100, "final_evaluation_seed": 900000, "final_evaluation_episodes": 100,
            "training_seed_rule": "50000 + 100 * replicate_index (zero based)",
            "final_episodes": "900000-900099 (common to every champion)",
            "evolution_threads_per_run": 1, "parallel_runs": workers,
            "selection": selection, "conditions": old["conditions"],
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "evaluator_sha256": hashlib.sha256(evaluator.read_bytes()).hexdigest(),
            "git_status": subprocess.check_output(["git", "status", "--short"], cwd=root, text=True)}
(output / "tracked_changes.diff").write_bytes(subprocess.check_output(["git", "diff", "--binary"], cwd=root))
manifest["untracked_coding_sha256"] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in [root / "exact_rl_tools/snn_coding.cxx", root / "exact_rl_tools/snn_coding.hxx"]}
snapshot = output / "source_snapshot"
snapshot.mkdir()
for path in [root / "exact_rl_tools/snn_coding.cxx", root / "exact_rl_tools/snn_coding.hxx",
             root / "exact_rl_tools/evaluate_cartpole_coding.cxx", Path(__file__).resolve()]:
    (snapshot / path.name).write_bytes(path.read_bytes())
(output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print("Output:", output, "parallel runs:", workers, flush=True)


def perform(job):
    label, model, replicate, args = job
    directory = output / label / f"run_{replicate + 1:02d}"
    directory.mkdir(parents=True, exist_ok=False)
    seed = 50000 + 100 * replicate
    for flag, value in [("--max_genomes", "2500"), ("--rl_episodes", "100"), ("--rl_seed", str(seed)),
                        ("--rl_evolution_seed", str(seed)), ("--output_directory", str(directory))]:
        args[args.index(flag) + 1] = value
    started = time.monotonic()
    (directory / "command.json").write_text(json.dumps(args, indent=2) + "\n")
    with (directory / "console.log").open("w") as log:
        process = subprocess.run(args, cwd=root, stdout=log, stderr=subprocess.STDOUT)
    result = {"condition": label, "replicate": replicate + 1, "training_seed": seed, "model": model,
              "returncode": process.returncode, "elapsed_seconds": time.monotonic() - started,
              "completed": (directory / "completed").exists()}
    if process.returncode or not result["completed"]:
        raise RuntimeError(f"Training failed: {directory}")
    with (directory / "rl_fitness_log.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 2500:
        raise RuntimeError(f"Candidate count mismatch: {directory}: {len(rows)}")
    result["evaluated_candidates"] = len(rows)
    result["training_best"] = max(float(row["avg_reward"]) for row in rows)
    files = list(directory.glob("global_best_genome_*.bin"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one champion: {directory}")
    def evaluate(eval_seed):
        text = subprocess.check_output([str(evaluator), str(files[0]), str(directory / "snn_coding_config.txt"),
                                        model, str(eval_seed), "100"], cwd=root, text=True)
        avg, best, worst, steps = text.strip().split(",")
        return {"seed": eval_seed, "episodes": 100, "average": float(avg), "best": float(best),
                "worst": float(worst), "steps": int(steps)}
    result["training_replay"] = evaluate(seed)
    if abs(result["training_replay"]["average"] - result["training_best"]) > 0.001:
        raise RuntimeError(f"Champion replay mismatch: {directory}: {result}")
    result["final_evaluation"] = evaluate(900000)
    (directory / "final_result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


jobs = []
for label, encoding, model in old["conditions"]:
    chosen = selection[label]
    example = next(r for r in old["runs"] if r["condition"] == label and r["hidden"] == chosen["hidden"]
                   and r["mutations"] == chosen["mutations"])
    for replicate in range(31):
        jobs.append((label, model, replicate, example["args"].copy()))

with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
    remaining = iter(jobs)
    active = {pool.submit(perform, job) for job in itertools.islice(remaining, workers)}
    while active:
        completed, active = concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED)
        for done in completed:
            result = done.result()
            print(result["condition"], result["replicate"], "train", result["training_best"], "final",
                  result["final_evaluation"]["average"], "seconds", round(result["elapsed_seconds"], 1), flush=True)
            job = next(remaining, None)
            if job is not None:
                active.add(pool.submit(perform, job))
print("All final runs complete", flush=True)
