#!/usr/bin/env python3
"""Compare the pinned Loyola CartPole network and EXACT on fixed observations."""
import argparse
import csv
import importlib.metadata
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import ANNarchy as ann
import numpy as np
import scipy.sparse

COMMIT = "3e13caed21df9fe2b6976d9caa450d4d5b32c2b8"
WEIGHTS = np.array([[1, .5, 1, .5, 8, 2, 1, 4], [.5, 1, .5, 1, 3, 5, 1, 8]])
INPUT_WEIGHTS = np.array([110., 120., 130., 140.])
OBSERVATIONS = [[0., 0., 0., 0.], [-.02, .03, -.15, .2], [.01, -.03, .08, -.12]]

parser = argparse.ArgumentParser()
parser.add_argument("--loyola", type=Path, required=True)
parser.add_argument("--exact-probe", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
repo, probe = args.loyola.resolve(), args.exact_probe.resolve()
source = subprocess.check_output(["git", "-C", str(repo), "show", COMMIT + ":NEAT/annarchy.py"])
with tempfile.TemporaryDirectory(prefix="loyola-connected-") as tmp:
    tmp = Path(tmp)
    module_path = tmp / "loyola_annarchy.py"
    module_path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("loyola_connected_reference", module_path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)

    class StopAtSimulation(Exception):
        pass

    class FakeEnv:
        def __init__(self, obs):
            self.obs = obs

        def reset(self, **kwargs):
            return np.asarray(self.obs), {}

    class FakeNeuron:
        I = 0.0

    def capture_currents(obs):
        nodes = [FakeNeuron() for _ in range(10)]

        def stop(duration):
            assert duration == 50.0
            raise StopAtSimulation

        with patch.object(reference.gym, "make", return_value=FakeEnv(obs)), \
             patch.object(reference.np.random, "uniform", return_value=INPUT_WEIGHTS.copy()), \
             patch.object(reference, "simulate", side_effect=stop):
            try:
                reference.cartpole(nodes, None, list(range(8)), [8, 9], [110., 150.])
            except StopAtSimulation:
                return [node.I for node in nodes[:8]]
        raise AssertionError("Reference did not reach simulation")

    def exact_trace(mode, obs):
        output = subprocess.check_output([str(probe), mode, *(str(x) for x in obs)], text=True)
        records = list(csv.reader(io.StringIO(output)))
        if records[0] != ["time", "node", "signal", "v", "u", "spike", "g_exc", "g_inh"]:
            raise ValueError("Unexpected EXACT probe output")
        nodes = [[None] * 50 for _ in range(10)]
        for row in records[1:-1]:
            t, node = int(row[0]), int(row[1])
            nodes[node][t] = {key: (float(val) if val else None)
                              for key, val in zip(records[0][2:], row[2:])}
        last = records[-1]
        assert last[0] == "scores" and all(all(x is not None for x in node) for node in nodes)
        return {"nodes": nodes, "spike_counts": [int(float(last[1])), int(float(last[2]))],
                "seeded_action": int(float(last[3]))}

    ann.setup(dt=1.0, num_threads=1)
    pop = ann.Population(geometry=10, neuron=reference.IZHIKEVICH)
    proj = ann.Projection(pre=pop, post=pop, target="exc")
    matrix = scipy.sparse.lil_matrix((10, 10))
    for output in range(2):
        for input_node in range(8):
            # ANNarchy connect_from_sparse expects pre-synaptic rows, post-synaptic columns.
            matrix[input_node, 8 + output] = WEIGHTS[output, input_node]
    proj.connect_from_sparse(matrix)
    monitor = ann.Monitor(pop, ["v", "u", "g_exc", "g_inh", "spike"])
    ann.compile(directory=str(tmp / "annarchy_build"), silent=True)
    for output in range(2):
        dendrite = proj.dendrite(8 + output)
        assert list(dendrite.pre_ranks) == list(range(8))
        np.testing.assert_allclose(dendrite.w, WEIGHTS[output], rtol=0, atol=1e-12)
    cases = []
    for obs in OBSERVATIONS:
        currents = capture_currents(obs)
        pop.reset()
        monitor.reset()
        pop.I = currents + [0., 0.]
        start = ann.get_current_step()
        ann.simulate(50.0)
        values = {name: monitor.get(name) for name in ("v", "u", "g_exc", "g_inh")}
        spikes = monitor.get("spike")
        ref_nodes = []
        for node in range(10):
            times = [int(t - start) for t in spikes[node]]
            ref_nodes.append([{"signal": int(t in times), "v": float(values["v"][t, node]),
                               "u": float(values["u"][t, node]), "spike": int(t in times),
                               "g_exc": float(values["g_exc"][t, node]),
                               "g_inh": float(values["g_inh"][t, node])} for t in range(50)])
        counts = [sum(row["spike"] for row in ref_nodes[i]) for i in (8, 9)]
        exact = {mode: exact_trace(mode, obs) for mode in ("passthrough", "spiking")}
        for node in range(8):
            assert [row["spike"] for row in exact["spiking"]["nodes"][node]] == [
                row["spike"] for row in ref_nodes[node]
            ], "The control must reproduce reference input spikes"
        if any(currents):
            assert any(row["g_exc"] > 0 for node in ref_nodes[8:] for row in node), "No reference propagation"
        comparisons = {}
        for mode, record in exact.items():
            comparisons[mode] = {
                "output_spike_counts": record["spike_counts"],
                "first_output_spike_mismatch": next(
                    ([t, n] for t in range(50) for n in (8, 9)
                     if record["nodes"][n][t]["spike"] != ref_nodes[n][t]["spike"]), None),
                "output_max_abs_v": max(abs(record["nodes"][n][t]["v"] - ref_nodes[n][t]["v"])
                                        for t in range(50) for n in (8, 9)),
                "output_max_abs_g_exc": max(abs(record["nodes"][n][t]["g_exc"] - ref_nodes[n][t]["g_exc"])
                                            for t in range(50) for n in (8, 9)),
                "output_max_abs_g_exc_reference_delayed_one_step": max(
                    abs(record["nodes"][n][t - 1]["g_exc"] - ref_nodes[n][t]["g_exc"])
                    for t in range(1, 50) for n in (8, 9)),
            }
        cases.append({"observation": obs, "currents": currents,
                      "reference": {"nodes": ref_nodes, "spike_counts": counts,
                                    "winner": None if counts[0] == counts[1] else int(counts[1] > counts[0])},
                      "exact": exact, "comparisons": comparisons})

report = {"reference_commit": COMMIT, "annarchy_version": importlib.metadata.version("ANNarchy"),
          "dt_ms": 1, "steps": 50, "input_weights": INPUT_WEIGHTS.tolist(),
          "edge_weights_output_by_input": WEIGHTS.tolist(), "cases": cases,
          "note": "Fixed observations independently reset between decisions. The zero-hidden-node graph is a test fixture constructed directly, not a CLI-generated training topology. The EXACT spiking-input variant is a validation control, not the existing small-encoding production route. All edges are positive; action ties use distinct RNG implementations."}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
for case in cases:
    print("observation", case["observation"], "reference", case["reference"]["spike_counts"],
          "passthrough", case["comparisons"]["passthrough"], "spiking-control", case["comparisons"]["spiking"])
print("Saved", args.output)
