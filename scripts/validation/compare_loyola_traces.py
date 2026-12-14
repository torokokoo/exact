#!/usr/bin/env python3
"""Compare a pinned Loyola checkout's coding/neuron traces with EXACT.

Requires ANNarchy, numpy, scipy, matplotlib and gymnasium. Run from an
environment whose bin directory (including cython and python-config) is on PATH.
"""
import argparse
import csv
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import ANNarchy as ann
import numpy as np
from scipy.special import erf

parser = argparse.ArgumentParser()
parser.add_argument("--loyola", type=Path, required=True)
parser.add_argument("--exact-probe", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
loyola = args.loyola.resolve()
probe = args.exact_probe.resolve()
commit = subprocess.check_output(["git", "-C", str(loyola), "rev-parse", "HEAD"], text=True).strip()
if commit != "b6b1b6d6296272d6cd8181f38b35efa5536f2835":
    raise ValueError("Reference checkout differs from audited commit: " + commit)
spec = importlib.util.spec_from_file_location("loyola_annarchy", loyola / "NEAT" / "annarchy.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


class Captured(Exception):
    pass


class FakeEnv:
    observation = [-0.5, 0.25, 0.0, 2.0]

    def reset(self, **kwargs):
        return np.array(self.observation), {}


class FakeNeuron:
    I = 0.0


class FakeMonitor:
    def reset(self):
        pass


neurons = [FakeNeuron() for _ in range(10)]


def stop_at_simulation(duration):
    assert duration == 50.0
    raise Captured


with patch.object(reference.gym, "make", return_value=FakeEnv()), \
     patch.object(reference.np.random, "uniform", return_value=np.array([110., 120., 130., 140.])), \
     patch.object(reference, "simulate", side_effect=stop_at_simulation):
    try:
        reference.cartpole(neurons, FakeMonitor(), list(range(8)), [8, 9], np.array([110., 150.]))
    except Captured:
        pass
    else:
        raise AssertionError("Loyola did not reach simulate")
reference_current = [n.I for n in neurons[:8]]
exact_current = [float(x) for x in subprocess.check_output([str(probe), "--signed-trace"], text=True).split(",")]
np.testing.assert_allclose(reference_current, exact_current, rtol=0, atol=1e-12)

# cartpole2/3 overwrite interval_limits for each feature, then use the final
# feature's limits for all four. Supply the same fixed Gaussian sample to make
# this source-code behavior deterministic and export the exact interval table.
sample = np.linspace(-3.0, 3.0, 1000)
limits = np.percentile(sample, (0.5 * (1 + erf(np.linspace(-10, 10, 21) / np.sqrt(2)))) * 100)
centers = ((limits[:-1] + limits[1:]) / 2 + 10) / 20
widths = (limits[1:] - limits[:-1]) / 40
large_traces = []
for label, observation in [("interior", [-0.5, 0.25, 0.0, 2.0]),
                           ("boundary", [float(limits[10])] * 4),
                           ("outside", [-5.0, 5.0, -5.0, 5.0])]:
    FakeEnv.observation = observation
    for function, current in [(reference.cartpole2, 20), (reference.cartpole3, 75)]:
        neurons = [FakeNeuron() for _ in range(120)]
        with patch.object(reference.gym, "make", return_value=FakeEnv()), \
             patch.object(reference.np.random, "normal", return_value=sample.copy()), \
             patch.object(reference, "simulate", side_effect=stop_at_simulation):
            try:
                function(neurons, FakeMonitor(), list(range(80)), list(range(80, 120)), np.array([110., 150.]))
            except Captured:
                pass
        ref = [n.I for n in neurons[:80]]
        data = [*(np.clip(observation, -10, 10) + 10) / 20, *centers, *widths]
        encoded = subprocess.check_output([str(probe), "--large-trace"],
                                          input=" ".join(map(str, data)), text=True)
        exact = [float(x) * current / 75 for x in encoded.strip().split(",")]
        large_traces.append({"case": label, "function": function.__name__, "observation": observation,
                             "current": current, "reference": ref, "exact": exact,
                             "different_channels": [i for i, (a, b) in enumerate(zip(ref, exact)) if a != b]})

ann.setup(dt=1.0, num_threads=1)
currents = [0.0, 20.0, 55.0, 75.0]
monitors = []
for neuron in [reference.LIF, reference.IZHIKEVICH]:
    pop = ann.Population(geometry=len(currents), neuron=neuron)
    pop.I = currents
    monitors.append(ann.Monitor(pop, ["v", "spike"] if neuron is reference.LIF else ["v", "u", "spike"]))

with tempfile.TemporaryDirectory(prefix="exact-loyola-annarchy-") as tmp:
    ann.compile(directory=tmp, silent=True)
    ann.simulate(50.0)
    recorded = []
    for monitor in monitors:
        recorded.append({"v": monitor.get("v"), "spikes": monitor.get("spike")})
    recovery = monitors[1].get("u")

results = []
for i, current in enumerate(currents):
    output = subprocess.check_output([str(probe), "--current-trace", str(current)], text=True)
    exact = np.array([[float(v) for v in row] for row in csv.reader(io.StringIO(output))])
    for model, idx, v_col, spike_col in [("LIF", 0, 1, 2), ("Izhikevich", 1, 3, 4)]:
        ref_v = recorded[idx]["v"][:, i]
        ref_spikes = list(recorded[idx]["spikes"][i])
        exact_spikes = np.where(exact[:, spike_col] > 0)[0].tolist()
        item = {"model": model, "current": current, "max_abs_v_difference": float(np.max(np.abs(ref_v-exact[:, v_col]))),
                "annarchy_spike_steps": ref_spikes, "exact_spike_steps": exact_spikes,
                "annarchy_v": ref_v.tolist(), "exact_v": exact[:, v_col].tolist()}
        if model == "Izhikevich":
            item["max_abs_u_difference"] = float(np.max(np.abs(recovery[:, i] - exact[:, 5])))
            item["annarchy_u"] = recovery[:, i].tolist()
            item["exact_u"] = exact[:, 5].tolist()
        results.append(item)

report = {"reference_commit": commit, "annarchy_version": ann.__version__, "dt_ms": 1.0,
          "signed_observation": [-0.5, 0.25, 0.0, 2.0], "signed_weights": [110, 120, 130, 140],
          "reference_signed_current": reference_current, "exact_signed_current": exact_current,
          "large_probe_note": "Synthetic evenly spaced sample and shared effective limits isolate bin membership. The probe bypasses CLI interval validation; repeated zero-width bins are not a valid run configuration.",
          "large_limits_from_fixed_sample": limits.tolist(), "large_traces": large_traces,
          "neuron_traces": results}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2) + "\n")
for item in results:
    print(item["model"], "I=", item["current"], "max |dv|=", item["max_abs_v_difference"],
          "spikes match=", item["annarchy_spike_steps"] == item["exact_spike_steps"],
          "max |du|=", item.get("max_abs_u_difference", "n/a"))
print("Signed currents match; saved", args.output)
for item in large_traces:
    print(item["function"], item["case"], "different channels:", item["different_channels"])
for item in results:
    assert item["annarchy_spike_steps"] == item["exact_spike_steps"]
    assert item["max_abs_v_difference"] < 1e-9
    assert item.get("max_abs_u_difference", 0) < 1e-9
