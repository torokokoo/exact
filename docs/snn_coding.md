# SNN input encoding and output decoding

`snn_rl_mt` supports reusable, channel-major encoders and temporal output decoders in `exact_rl_tools/snn_coding.hxx`. Names identify the mechanism and author. Existing scripts accept `paper_small_signed` as an alias for `loyola_signed_current` and `paper_spike_count` as an alias for `loyola_spike_count`. Logs emit canonical names. No training campaign is required to test the components.

All author-named encoders, decoders, neuron implementations and their combinations in EXACT are **adaptations inspired by the cited work**. Their names and historical `paper_*` aliases do not imply a reproduction or full equivalence. Individual mathematical properties may be validated independently; see [the Loyola comparison](validation/cartpole_loyola.md).

## Methods

| Input encoding | Channels per feature | Signal |
|---|---:|---|
| `direct` | 1 | Clipped observation held throughout the window |
| `loyola_signed_current` | 2 | Negative/positive raw magnitudes times fixed feature weights from Uniform(110,150) |
| `loyola_interval_single_spike` | K (default 5) | One unit pulse at step 0 in `min(floor(x*K), K-1)` |
| `loyola_temporal_latency` | 1 | Unit pulse at `ceil(x*(T-1))` |
| `schuman_binning_spike_train` | K | Select bin, compute residual `f=x*K-bin`, emit `min(floor(P*f)+1,P)` consecutive unit pulses starting at 0 |
| `loyola_large_single_spike` | 20 | Unit pulse at 0 in each active interval |
| `loyola_large_multi_spike` | 20 | Sustained external current in each active interval; input LIF-paper or Izhikevich neurons generate spikes |
| `esser_stochastic_rate` | 1 | Independent Bernoulli(x) trial per step |
| `cramer_inverse_latency` | 1 | Pulse at `ceil(tau*log(x/(x-threshold)))`; no pulse when `x<=threshold` or latency exceeds the window |

Except for direct and signed current, inputs must be normalized using explicit per-feature `--rl_observation_min` and `--rl_observation_max`. Values are clipped to those bounds and mapped to [0,1]. Nonfinite observations and invalid bounds are rejected. Bounds are never learned from evaluation episodes.

The signed-current control encoder differs from the five-interval classifier encoder. These are separate choices. Spike-producing encoders use passthrough boundary nodes; multi-spike large input uses the selected paper neuron model at the boundary, so the current itself is not mistaken for spikes.

| Output decoding | Readout |
|---|---|
| `loyola_spike_count` | Sum output spikes within each action population |
| `loyola_first_spike` | Earliest spike in each population; simulate the full window |
| `cramer_max_membrane_potential` | Maximum output membrane potential over neurons and time in each population |
| `discrete_argmax` | Historical argmax of summed analog outputs |
| `continuous_tanh` | Historical tanh of mean analog outputs |

The three author-named decoders require discrete actions and LIF, LIF-paper or Izhikevich outputs. `--rl_outputs_per_action` defaults to 1; 10 reproduces the population size described for Loyola's large CartPole route. Output names include the population index and remain fixed during evolution. Ties select uniformly **among tied actions** with a seeded generator. Complete silence makes all actions eligible. First-spike raw trace columns hold latency in steps, with -1 for silence. Other raw columns contain counts or peak potentials. Potential readout uses pre-reset potentials, including negative values. LIF already stores pre-reset values; LIF-paper and Izhikevich now preserve them separately.

## Configuration and reproducibility

`--rl_t_sim` is the number of 1 ms steps for the existing paper models, including step 0. It must be positive and is no longer fixed to 50 for spike count. EXACT LIF uses its historical dimensionless recurrence. Each environment decision resets neural state, as before. The upper temporal endpoint maps to step `T-1`. Inverse latency rounds upward to the next tick. In `snn_rl_mt`, `--rl_evolution_seed` controls genome initialization and evolution, defaults to `--rl_seed`, and is recorded in `snn_coding_config.txt`. Use one worker for reproducible evolutionary ordering; concurrent completion order can change results. `--max_genomes` limits dispatched candidates, and wall-clock termination may stop earlier; local search can perform extra evaluations per candidate.

Additional options:

- `--rl_encoding_bins K` (5), `--rl_encoding_max_spikes P` (5; must fit the window for Schuman).
- `--rl_input_threshold` (0.2), `--rl_input_tau` (5 ms) for inverse latency.
- `--rl_large_current` (0 selects 75 for LIF-paper or 20 for Izhikevich).
- `--rl_large_centers` and `--rl_large_half_widths`: explicit normalized interval data, feature-major, 20 values per feature. Interval membership is closed (`abs(x-center)<=half_width`); overlaps activate multiple channels, gaps activate none.
- Alternatively, `--rl_large_mean`, `--rl_large_stddev`, `--rl_large_half_width`: one value per feature. Generate 20 Gaussian centers per feature once with `--rl_seed`; widths are fixed per feature. Centers are not clipped or sorted. Explicit intervals and Gaussian generation are mutually exclusive.

The run writes `snn_coding_config.txt` beside `rl_fitness_log.csv`, preserving effective centers, widths, normalization bounds, signed input weights, seed, window and coding parameters at full double precision. Persisted centers can be reused across standard-library implementations whose normal distributions may differ. Input Bernoulli sampling uses a separate deterministic stream derived from episode seed and decision index; tie-breaking does not consume that stream. No shared mutable RNG is used across workers.

Example short run (creates a new output directory; run only when training is desired):

```sh
sh scripts/base_run/snn_rl_coding.sh loyola_interval_single_spike loyola_first_spike izhikevich
sh scripts/base_run/snn_rl_coding.sh loyola_large_multi_spike loyola_spike_count lif_paper
```

The script's normalization and Gaussian parameters are illustrative EXACT choices, not a published preset. Existing signed-current scripts remain supported. Signed current can now be combined with the other compatible decoders; historical edge scaling settings retain their existing meaning.

## Sources and adaptations

- Loyola-Jara et al., [Evolving spiking neural networks: the role of neuron models and encoding schemes in neuromorphic learning](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1697163/full), published 2026. The article distinguishes signed-current control, large encodings, and interval/temporal classification. A later audit of the [reference repository](https://github.com/bastianloyola/ANNarchy-NEAT) found material differences in input spiking, intervals and the documented protocol. See [the pinned-code comparison and traces](validation/cartpole_loyola.md). Gaussian parameters must be supplied explicitly; none are advertised as a published reproduction.
- Schuman et al., [Non-Traditional Input Encoding Schemes for Spiking Neuromorphic Systems](https://www.osti.gov/servlets/purl/1607189), 2019, hierarchical binning plus spike count equation (2). This implementation chooses the simple intra-bin mapping, unit charge and one pulse per tick. It does not implement all charge-injection/flip-flop/triangle combinations.
- Elbrecht and Schuman, [Neuroevolution of Spiking Neural Networks Using Compositional Pattern Producing Networks](https://www.osti.gov/servlets/purl/1649077), 2020, describes binning with varying spike train length.
- Esser et al., *Backpropagation for Energy-Efficient Neuromorphic Computing* (2015): Bernoulli input sampling as specified in the supplied document.
- Cramer et al., *Surrogate gradients for analog neuromorphic computing* (2022): inverse LIF input latency and max-over-time potential. EXACT uses its existing spiking output neuron models and pre-reset potential readout; this is an adaptation of the readout rule, not a reproduction of Cramer's nonspiking output dynamics or surrogate-gradient training.

## Verification

```sh
cmake -S . -B build_rl -DEXACT_ENABLE_ASAN=OFF
cmake --build build_rl --target snn_rl_mt test_snn_coding test_rl_tools_environments
build_rl/exact_rl_tools/test_snn_coding
build_rl/exact_rl_tools/test_rl_tools_environments
python3 exact_rl_tools/test_cartpole_gymnasium.py build_rl/exact_rl_tools/test_rl_tools_environments
python3 exact_rl_tools/test_snn_rl_reproducibility.py build_rl/multithreaded/snn_rl_mt
```

Tests cover analytic signal examples, interval endpoints, Schuman residual counts, inverse latency silence, Bernoulli and Gaussian determinism, grouped voting, simultaneous/silent first spikes, negative peak potentials, finite-value validation, and short in-process CartPole evaluations for every new encoder/decoder with both paper neuron models. These are integration checks rather than a training campaign. Cross-engine ANNarchy parity and Ubuntu validation remain separate checks.
