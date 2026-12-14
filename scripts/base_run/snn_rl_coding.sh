#!/bin/sh
# Short configurable run demonstrating all SNN encodings/readouts. Does not overwrite an existing run.
set -eu
repo_root="$(CDPATH= cd "$(dirname "$0")/../.." && pwd)"
encoding="${1:-loyola_interval_single_spike}"
decoder="${2:-loyola_spike_count}"
model="${3:-lif_paper}"
output_dir="${4:-$repo_root/test_output/coding_$(date +%Y%m%d_%H%M%S)}"
if [ -e "$output_dir" ]; then
    echo "Output already exists: $output_dir" >&2
    exit 1
fi
mkdir -p "$output_dir"
# Gaussian parameters below are an EXACT example in normalized coordinates, not a published preset.
set --
case "$encoding" in
    loyola_large_*) set -- --rl_large_mean 0.5 0.5 0.5 0.5 \
        --rl_large_stddev 0.2 0.2 0.2 0.2 --rl_large_half_width 0.1 0.1 0.1 0.1 \
        --rl_outputs_per_action 10 ;;
esac
exec "$repo_root/build_rl/multithreaded/snn_rl_mt" \
    --number_threads 1 --rl_environment cartpole --rl_episodes 1 --rl_max_steps 20 \
    --rl_t_sim 50 --rl_input_encoding "$encoding" --rl_action_decoder "$decoder" \
    --rl_observation_min -2.4 -10 -0.20944 -10 --rl_observation_max 2.4 10 0.20944 10 \
    --rl_seed 1337 --rl_seed_hidden_nodes 4 --rl_local_search none \
    --number_islands 2 --island_size 2 --max_genomes 4 --num_mutations 2 \
    --output_directory "$output_dir" --possible_node_types "$model" \
    --std_message_level INFO --file_message_level INFO "$@"
