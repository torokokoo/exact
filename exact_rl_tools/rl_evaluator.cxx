#include "rl_evaluator.hxx"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

#include "common/log.hxx"
#include "rnn/generate_nn.hxx"
#include "rnn/izhikevich_node.hxx"
#include "rnn/lif_node.hxx"
#include "rnn/lif_paper_node.hxx"
#include "rnn/rnn.hxx"
#include "rnn/rnn_edge.hxx"
#include "rnn/rnn_node.hxx"

using std::string;
using std::vector;

namespace {

RNN_Node_Interface* create_rl_boundary_node(
    int32_t node_type, int32_t& node_innovation, int32_t layer_type, double depth, const string& parameter_name
) {
    if (node_type == LIF_NODE) {
        return new LIF_Node(++node_innovation, layer_type, depth, parameter_name);
    }
    if (node_type == LIF_PAPER_NODE) {
        return new LIF_Paper_Node(++node_innovation, layer_type, depth, parameter_name);
    }
    if (node_type == IZHIKEVICH_NODE) {
        return new Izhikevich_Node(++node_innovation, layer_type, depth, parameter_name);
    }
    return new RNN_Node(++node_innovation, layer_type, depth, node_type, parameter_name);
}

}  // namespace

vector<double> generate_paper_input_weights(
    int32_t number_observations, int32_t seed, double min_weight, double max_weight
) {
    vector<double> weights(number_observations, 0.0);
    std::minstd_rand0 generator(seed);
    std::uniform_real_distribution<double> distribution(min_weight, max_weight);
    for (int32_t i = 0; i < number_observations; i++) {
        weights[i] = distribution(generator);
    }
    return weights;
}

vector<string> get_rl_encoded_observation_names(const RLEnvironmentSpec& spec, const RLEvaluationOptions& options) {
    if (options.input_encoding == RLInputEncoding::DIRECT) {
        return spec.observation_names;
    }

    if (options.input_encoding != RLInputEncoding::PAPER_SMALL_SIGNED) {
        vector<string> names;
        int channels = snn_channels_per_feature(options.input_encoding, options.coding);
        for (const auto& name : spec.observation_names) {
            for (int i = 0; i < channels; ++i) {
                names.push_back(name + "_channel_" + std::to_string(i));
            }
        }
        return names;
    }
    vector<string> names;
    names.reserve(spec.observation_names.size() * 2);
    for (const auto& name : spec.observation_names) {
        names.push_back(name + "_neg");
        names.push_back(name + "_pos");
    }
    return names;
}

vector<double> encode_rl_observation(const vector<double>& observation, const RLEvaluationOptions& options) {
    for (double value : observation) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("Nonfinite observation");
        }
    }
    if (options.input_encoding == RLInputEncoding::DIRECT) {
        vector<double> encoded(observation.size(), 0.0);
        for (int32_t i = 0; i < (int32_t) observation.size(); i++) {
            encoded[i] = std::max(-options.observation_clip, std::min(options.observation_clip, observation[i]));
        }
        return encoded;
    }

    if (options.input_encoding != RLInputEncoding::PAPER_SMALL_SIGNED) {
        validate_snn_coding(options.input_encoding, options.coding, observation.size(), options.t_sim);
        vector<double> normalized;
        for (size_t i = 0; i < observation.size(); ++i) {
            if (!std::isfinite(observation[i])) {
                throw std::invalid_argument("Nonfinite observation");
            }
            normalized.push_back(
                (std::clamp(observation[i], options.coding.observation_min[i], options.coding.observation_max[i])
                 - options.coding.observation_min[i])
                / (options.coding.observation_max[i] - options.coding.observation_min[i])
            );
        }
        return normalized;
    }
    if (options.paper_input_weights.size() != observation.size()) {
        Log::fatal(
            "paper_small_signed expected %d input weights but received %d.\n", observation.size(),
            options.paper_input_weights.size()
        );
        exit(1);
    }

    vector<double> encoded;
    encoded.reserve(observation.size() * 2);
    for (int32_t i = 0; i < (int32_t) observation.size(); i++) {
        double value = observation[i];
        double weight = options.paper_input_weights[i];
        encoded.push_back(std::max(-value, 0.0) * weight);
        encoded.push_back(std::max(value, 0.0) * weight);
    }
    return encoded;
}

RNN_Genome* create_rl_seed_genome(
    const RLEnvironmentSpec& spec, int32_t hidden_nodes, WeightRules* weight_rules, const RLEvaluationOptions& options,
    int32_t seed_node_type
) {
    vector<RNN_Node_Interface*> nodes;
    vector<RNN_Edge*> edges;
    vector<RNN_Recurrent_Edge*> recurrent_edges;

    int32_t node_innovation = 0;
    int32_t edge_innovation = 0;

    bool use_paper_output = is_spike_decoder(options.action_decoder);
    vector<string> input_parameter_names = get_rl_encoded_observation_names(spec, options);

    vector<RNN_Node_Interface*> input_nodes;
    for (const auto& name : input_parameter_names) {
        RNN_Node_Interface* input_node = create_rl_boundary_node(
            options.input_encoding == RLInputEncoding::LOYOLA_LARGE_MULTI_SPIKE ? options.input_node_type
                                                                                : INPUT_NODE_GP,
            node_innovation, INPUT_LAYER, 0.0, name
        );
        nodes.push_back(input_node);
        input_nodes.push_back(input_node);
    }

    vector<RNN_Node_Interface*> hidden_nodes_vector;
    for (int32_t i = 0; i < hidden_nodes; i++) {
        RNN_Node_Interface* hidden_node = create_hidden_node(seed_node_type, node_innovation, 0.5);
        nodes.push_back(hidden_node);
        hidden_nodes_vector.push_back(hidden_node);
    }

    vector<RNN_Node_Interface*> output_nodes;
    vector<string> output_names;
    for (const auto& action : spec.action_names) {
        for (int i = 0; i < options.coding.outputs_per_action; ++i) {
            output_names.push_back(
                options.coding.outputs_per_action == 1 ? action : action + "_population_" + std::to_string(i)
            );
        }
    }
    for (const auto& name : output_names) {
        RNN_Node_Interface* output_node = create_rl_boundary_node(
            use_paper_output ? seed_node_type : SIMPLE_NODE, node_innovation, OUTPUT_LAYER, 1.0, name
        );
        nodes.push_back(output_node);
        output_nodes.push_back(output_node);
    }

    for (auto input_node : input_nodes) {
        for (auto hidden_node : hidden_nodes_vector) {
            edges.push_back(new RNN_Edge(++edge_innovation, input_node, hidden_node));
        }
    }

    for (auto hidden_node : hidden_nodes_vector) {
        for (auto output_node : output_nodes) {
            edges.push_back(new RNN_Edge(++edge_innovation, hidden_node, output_node));
        }
    }
    if (options.paper_direct_input_output) {
        for (auto input_node : input_nodes) {
            for (auto output_node : output_nodes) {
                edges.push_back(new RNN_Edge(++edge_innovation, input_node, output_node));
            }
        }
    }

    RNN_Genome* genome = new RNN_Genome(nodes, edges, recurrent_edges, weight_rules);
    genome->set_parameter_names(input_parameter_names, output_names);
    return genome;
}

void apply_rl_paper_genome_settings(
    RNN_Genome* genome, const RLEvaluationOptions& options, bool scale_current_weights
) {
    if (options.input_encoding != RLInputEncoding::PAPER_SMALL_SIGNED) {
        return;
    }

    genome->set_edge_weight_bound(options.paper_edge_weight_bound);
    if (!scale_current_weights || options.paper_edge_weight_scale == 1.0) {
        return;
    }

    vector<double> parameters;
    genome->get_weights(parameters);
    double max_abs_parameter = 0.0;
    for (double parameter : parameters) {
        max_abs_parameter = std::max(max_abs_parameter, std::abs(parameter));
    }
    double already_scaled_threshold = options.paper_edge_weight_bound;
    if (already_scaled_threshold <= 0.0) {
        already_scaled_threshold = 10.0 * options.paper_edge_weight_scale;
    } else {
        already_scaled_threshold = already_scaled_threshold / options.paper_edge_weight_scale;
    }
    if (max_abs_parameter > already_scaled_threshold) {
        return;
    }

    for (double& parameter : parameters) {
        parameter *= options.paper_edge_weight_scale;
    }
    genome->set_weights(parameters);
    genome->get_weights(parameters);
    genome->set_initial_parameters(parameters);
    genome->set_best_parameters(parameters);
}

std::vector<double> decode_rl_action(
    RNN* rnn, const std::vector<double>& observation, int32_t number_outputs, const RLEvaluationOptions& options,
    std::vector<double>* raw_outputs, std::vector<RNNNodeTraceRow>* neuron_trace, int32_t env_step,
    std::minstd_rand0* action_rng
) {
    vector<double> encoded_observation = encode_rl_observation(observation, options);
    std::minstd_rand0 local_rng(options.seed + std::max(env_step, 0));
    std::minstd_rand0* rng = action_rng == nullptr ? &local_rng : action_rng;
    // Separate stream keeps stochastic inputs independent of action tie-breaking.
    std::minstd_rand0 input_rng(
        static_cast<unsigned>(options.seed) + static_cast<unsigned>(std::max(env_step, 0)) * 104729U
    );
    SNNMatrix inputs;
    if (options.input_encoding == RLInputEncoding::PAPER_SMALL_SIGNED) {
        for (double v : encoded_observation) {
            inputs.push_back(vector<double>(options.t_sim, v));
        }
    } else {
        inputs = encode_snn_input(
            encoded_observation, options.input_encoding, options.coding, options.t_sim, options.input_node_type,
            input_rng
        );
    }
    vector<vector<double>> expected_outputs(number_outputs, vector<double>(options.t_sim, 0.0));
    auto predictions = rnn->get_predictions(inputs, expected_outputs, false, 0.0);
    if (neuron_trace != nullptr) {
        rnn->get_snn_node_traces(env_step, *neuron_trace);
    }
    SNNMatrix outputs(number_outputs, vector<double>(options.t_sim));
    if (options.action_decoder == RLActionDecoder::CRAMER_MAX_MEMBRANE_POTENTIAL) {
        outputs = rnn->get_output_membrane_potentials();
    } else {
        for (int t = 0; t < options.t_sim; ++t) {
            for (int n = 0; n < number_outputs; ++n) {
                outputs[n][t] = predictions[t * number_outputs + n];
            }
        }
    }
    vector<double> action_scores =
        snn_action_scores(outputs, options.action_decoder, options.coding.outputs_per_action);
    if (raw_outputs != nullptr) {
        *raw_outputs = action_scores;
        if (options.action_decoder == RLActionDecoder::LOYOLA_FIRST_SPIKE) {
            for (double& score : *raw_outputs) {
                score = score != -std::numeric_limits<double>::max() ? -score : -1.0;
            }
        }
    }
    if (is_spike_decoder(options.action_decoder)) {
        return {static_cast<double>(select_snn_action(action_scores, *rng))};
    }
    if (options.action_decoder == RLActionDecoder::DISCRETE_ARGMAX) {
        return {
            static_cast<double>(std::max_element(action_scores.begin(), action_scores.end()) - action_scores.begin())
        };
    }

    vector<double> continuous_action(number_outputs, 0.0);
    for (int32_t i = 0; i < number_outputs; i++) {
        continuous_action[i] = std::tanh(action_scores[i] / std::max(1, options.t_sim));
    }
    return continuous_action;
}

RLEvaluation evaluate_rl_genome(RNN_Genome* genome, const RLEvaluationOptions& options) {
    auto start = std::chrono::system_clock::now();
    RNN* rnn = genome->get_rnn();
    int32_t number_outputs = genome->get_number_outputs();
    int32_t max_steps = options.max_steps;
    if (max_steps <= 0) {
        max_steps = get_rl_environment_spec(options.environment_name).default_max_steps;
    }

    double total_reward = 0.0;
    double episode_best_reward = -std::numeric_limits<double>::max();
    double episode_worst_reward = std::numeric_limits<double>::max();
    int32_t total_steps = 0;

    for (int32_t episode = 0; episode < options.episodes; episode++) {
        std::unique_ptr<RLEnvironment> env = make_rl_environment(options.environment_name);
        vector<double> observation = env->reset(options.seed + episode);
        std::minstd_rand0 action_rng(options.seed + episode);
        double episode_reward = 0.0;

        RLEvaluationOptions episode_options = options;
        episode_options.seed = options.seed + episode;
        for (int32_t step = 0; step < max_steps; step++) {
            vector<double> action = decode_rl_action(
                rnn, observation, number_outputs, episode_options, nullptr, nullptr, step, &action_rng
            );
            RLStepResult result = env->step(action);
            episode_reward += result.reward;
            total_steps++;
            observation = result.observation;

            if (result.terminated) {
                break;
            }
        }

        total_reward += episode_reward;
        episode_best_reward = std::max(episode_best_reward, episode_reward);
        episode_worst_reward = std::min(episode_worst_reward, episode_reward);
    }

    delete rnn;
    auto end = std::chrono::system_clock::now();
    long eval_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    return {total_reward / options.episodes, episode_best_reward, episode_worst_reward, total_steps, eval_ms};
}

std::vector<RLTraceRow> trace_rl_episode(RNN_Genome* genome, const RLEvaluationOptions& options) {
    return trace_rl_episode(genome, options, nullptr);
}

std::vector<RLTraceRow> trace_rl_episode(
    RNN_Genome* genome, const RLEvaluationOptions& options, std::vector<RNNNodeTraceRow>* neuron_trace
) {
    RNN* rnn = genome->get_rnn();
    int32_t number_outputs = genome->get_number_outputs();
    int32_t max_steps = options.max_steps;
    if (max_steps <= 0) {
        max_steps = get_rl_environment_spec(options.environment_name).default_max_steps;
    }

    std::unique_ptr<RLEnvironment> env = make_rl_environment(options.environment_name);
    vector<double> observation = env->reset(options.seed);
    std::minstd_rand0 action_rng(options.seed);
    vector<RLTraceRow> trace;

    for (int32_t step = 0; step < max_steps; step++) {
        vector<double> raw_outputs;
        vector<double> action =
            decode_rl_action(rnn, observation, number_outputs, options, &raw_outputs, neuron_trace, step, &action_rng);
        RLStepResult result = env->step(action);
        trace.push_back({step, observation, raw_outputs, action, result.reward, result.terminated});
        observation = result.observation;
        if (result.terminated) {
            break;
        }
    }

    delete rnn;
    return trace;
}
