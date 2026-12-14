#!/usr/bin/env python3
"""Inventory reachable Loyola Git config and SQLite blobs against CartPole table 3."""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re
import sqlite3
import statistics
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument("repository", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
repo = str(args.repository.resolve())


def git(*cmd):
    return subprocess.check_output(["git", "-C", repo, *cmd])


# Table 3 values as printed, in order. Matching all fields is stronger than
# matching just K and T; the names of the four mutation fields are inferred.
fields = ["keep", "threshold", "noCrossoverOff", "probabilityWeightMutated",
          "probabilityAddNodeSmall", "probabilityAddLink_small", "probabilityAddNodeLarge",
          "probabilityAddLink_Large", "c1", "c2", "c3"]
table = {
    "small_izh": [".577", "3.241", ".329", ".851", ".0305", ".0436", ".0417", ".0789", ".53", ".959", ".306"],
    "small_lif": [".463", "3.79", ".295", ".847", ".0336", ".015", ".0733", ".16", ".981", ".94", ".41"],
    "large_multi_izh": [".55", "3.296", ".23", ".732", ".039", ".012", ".37", ".125", "1.237", "1.215", ".418"],
    "large_single_izh": [".48", "3.722", ".27", ".813", ".027", ".025", ".177", ".115", ".977", ".743", ".378"],
    "large_multi_lif": [".463", "2.195", ".199", ".781", ".037", ".026", ".369", ".122", "1.362", "1.498", ".386"],
    "large_single_lif": [".443", "2.083", ".299", ".895", ".033", ".044", ".168", ".173", "1.436", "1.057", ".426"],
}


def matches(values, expected):
    return all(abs(a - float(b)) <= float(Decimal(5).scaleb(Decimal(b).as_tuple().exponent - 1)) + 1e-12
               for a, b in zip(values, expected))


objects = []
for line in git("rev-list", "--objects", "--all").decode().splitlines():
    sha, separator, name = line.partition(" ")
    if separator and name.lower().endswith((".cfg", ".ini", ".db", ".sqlite", ".sqlite3")):
        objects.append((sha, name))
config_hits = []
db_summary = []
parsed_configs = 0
with tempfile.TemporaryDirectory(prefix="loyola-audit-") as tmp:
    for sha, path in objects:
        data = git("cat-file", "blob", sha)
        if path.lower().endswith((".cfg", ".ini")):
            pairs = {}
            for line in data.decode("utf-8", "replace").splitlines():
                key, sep, value = line.strip().partition("=")
                if sep:
                    pairs[key] = value
            try:
                values = [float(pairs[key]) for key in fields]
            except (KeyError, ValueError):
                continue
            parsed_configs += 1
            for name, expected in table.items():
                if matches(values, expected):
                    history = git("log", "--all", "--format=%H %as %s", "--find-object=" + sha).decode().splitlines()
                    config_hits.append({"condition": name, "blob": sha, "path": path,
                                        "parameters": dict(zip(fields, values)),
                                        "other_config": {k: pairs.get(k) for k in
                                                         ("function", "numberGenomes", "evolutions",
                                                          "numberInputs", "numberOutputs", "inputWeights")},
                                        "change_commits": history})
        else:
            file = Path(tmp) / "study.sqlite"
            file.write_bytes(data)
            try:
                con = sqlite3.connect("file:" + str(file) + "?mode=ro", uri=True)
                try:
                    studies = con.execute("SELECT study_name FROM studies").fetchall()
                    states = dict(con.execute("SELECT state, count(*) FROM trials GROUP BY state").fetchall())
                    keys = [x[0] for x in con.execute("SELECT DISTINCT param_name FROM trial_params ORDER BY param_name")]
                    trials = {}
                    for trial, name, value in con.execute("SELECT trial_id, param_name, param_value FROM trial_params"):
                        trials.setdefault(trial, {})[name] = value
                    trial_matches = []
                    for trial, params in trials.items():
                        if not all(key in params for key in fields):
                            continue
                        for condition, expected in table.items():
                            if matches([params[key] for key in fields], expected):
                                trial_matches.append({"trial_id": trial, "condition": condition})
                    db_summary.append({"blob": sha, "path": path, "studies": [x[0] for x in studies],
                                       "states": states, "parameter_names": keys, "table3_matches": trial_matches})
                finally:
                    con.close()
            except sqlite3.DatabaseError as exc:
                db_summary.append({"blob": sha, "path": path, "error": str(exc)})
            file.unlink()

refs = git("for-each-ref", "--format=%(refname:short) %(objectname) %(committerdate:iso-strict) %(subject)",
           "refs/remotes/origin").decode().splitlines()
samples = {}
for group in ("A-LIF", "A-IZ"):
    entries = git("ls-tree", "-r", "origin/main", "Resultados-Pruebas/" + group).decode().splitlines()
    values = []
    for entry in entries:
        metadata, path = entry.split("\t", 1)
        if not re.search(r"/trial-\d+/results\.txt$", path):
            continue
        text = git("cat-file", "blob", metadata.split()[2]).decode("utf-8", "replace")
        fitness = re.findall(r"Genome fitness:\s*([-+0-9.eE]+)", text)
        if len(fitness) == 1:
            values.append({"path": path, "fitness": float(fitness[0])})
    numbers = [item["fitness"] for item in values]
    samples[group] = {"source": "origin/main", "n": len(numbers), "fitness": values,
                      "mean": statistics.mean(numbers) if numbers else None,
                      "sample_sd": statistics.stdev(numbers) if len(numbers) > 1 else None}
report = {"method": "Unique reachable Git objects; paths shown by rev-list are representative. "
                    "Matches use table 3 rounding tolerance and inferred field mapping; verify provenance separately.",
          "refs": refs, "reachable_config_blobs": sum(p.lower().endswith((".cfg", ".ini")) for _, p in objects),
          "configs_with_all_fields": parsed_configs, "database_blobs": len(db_summary),
          "matches_by_condition": dict(Counter(hit["condition"] for hit in config_hits)),
          "config_matches": config_hits, "database_summary": db_summary,
          "historical_result_samples": samples}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2) + "\n")
print("configs", report["reachable_config_blobs"], "parsed", parsed_configs, "matches", report["matches_by_condition"])
print("databases", len(db_summary), "report", args.output)
