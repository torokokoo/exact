#!/usr/bin/env python3
"""Compare native CartPole trajectories against Gymnasium from identical states."""
import csv
import io
import subprocess
import sys

import gymnasium as gym
import numpy as np

trace = subprocess.check_output([sys.argv[1], "--cartpole-trace"], text=True)
env = gym.make("CartPole-v1")
episodes = steps = truncated_episodes = 0
for row in csv.reader(io.StringIO(trace)):
    if row[0] == "reset":
        env.reset(seed=int(row[1]))
        # Gymnasium's NumPy RNG differs from EXACT's; inject the exact initial state.
        env.unwrapped.state = tuple(map(float, row[2:]))
        episodes += 1
        continue
    observation, reward, terminated, truncated, _ = env.step(int(row[1]))
    expected = np.array(row[4:], dtype=float)
    np.testing.assert_allclose(observation, expected, rtol=1e-6, atol=1e-7)
    assert reward == float(row[2]) and terminated == bool(int(row[3]))
    # Restart each next step from the same double-precision state to avoid
    # exponential amplification of tiny cross-language arithmetic differences.
    env.unwrapped.state = expected
    steps += 1
    truncated_episodes += int(truncated)
env.close()
print(f"Gymnasium {gym.__version__}: {episodes} matched trajectories, {steps} steps, {truncated_episodes} time limits")
