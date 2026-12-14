#!/usr/bin/env python3
"""Summarize completed final runs, explicitly distinguishing partial campaigns."""
import csv
import json
from pathlib import Path
import statistics
import sys

directory = Path(sys.argv[1]).resolve()
manifest = json.loads((directory / "manifest.json").read_text())
rows = []
for label, _, _ in manifest["conditions"]:
    records = [json.loads(p.read_text()) for p in sorted((directory / label).glob("run_*/final_result.json"))]
    scores = [r["final_evaluation"]["average"] for r in records]
    row = {"condition": label, "runs_completed": len(scores),
           "runs_expected": manifest["training_replicates_per_condition"],
           "complete": len(scores) == manifest["training_replicates_per_condition"],
           "mean": statistics.mean(scores) if scores else None,
           "sample_sd": statistics.stdev(scores) if len(scores) > 1 else None,
           "minimum": min(scores) if scores else None, "maximum": max(scores) if scores else None,
           "scores": scores}
    rows.append(row)
out = {"complete": all(row["complete"] for row in rows),
       "note": "Each score is a champion's mean across common reserved episodes; incomplete conditions are interim only.",
       "conditions": rows}
(directory / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
with (directory / "summary.csv").open("w", newline="") as f:
    fields = ["condition", "runs_completed", "runs_expected", "complete", "mean", "sample_sd", "minimum", "maximum"]
    writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
print("Campaign complete:", out["complete"])
for row in rows:
    print(row["condition"], row["runs_completed"], "/", row["runs_expected"], "mean", row["mean"])
