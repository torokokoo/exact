#ifndef EXACT_RL_TOOLS_EVALUATOR_HXX
#define EXACT_RL_TOOLS_EVALUATOR_HXX

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "exact_rl_tools/rl_environment.hxx"
#include "exact_rl_tools/snn_coding.hxx"
#include "rnn/rnn_genome.hxx"
#include "weights/weight_rules.hxx"

struct RLEvaluationOptions {
    std::string environment_name = "cartpole";
    int32_t episodes = 3;
    int32_t t_sim = 5;
    int32_t max_steps = 0;
    int32_t seed = 1337;
    RLActionDecoder action_decoder = RLActionDecoder::DISCRETE_ARGMAX;
    RLInputEncoding input_encoding = RLInputEncoding::DIRECT;
    SNNCodingOptions coding;
    int32_t input_node_type = LIF_PAPER_NODE;
    double observation_clip = 10.0;
    double paper_input_weight_min = 110.0;
    double paper_input_weight_max = 150.0;
    double paper_edge_weight_bound = 10.0;
    double paper_edge_weight_scale = 1.0;
    bool paper_direct_input_output = false;
    std::vector<double> paper_input_weights;
};

struct RLEvaluation {
    double average_reward = 0.0;
    double episode_best_reward = 0.0;
    double episode_worst_reward = 0.0;
    int32_t total_steps = 0;
    long evaluation_milliseconds = 0;
};

struct RLTraceRow {
    int32_t step;
    std::vector<double> observation;
    std::vector<double> raw_action_output;
    std::vector<double> action;
    double reward;
    bool terminated;
};

RLInputEncoding parse_rl_input_encoding(const std::string& encoding);
std::string rl_input_encoding_name(RLInputEncoding encoding);
std::vector<double> generate_paper_input_weights(
    int32_t number_observations, int32_t seed, double min_weight, double max_weight
);
std::vector<std::string> get_rl_encoded_observation_names(
    const RLEnvironmentSpec& spec, const RLEvaluationOptions& options
);
std::vector<double> encode_rl_observation(const std::vector<double>& observation, const RLEvaluationOptions& options);
RNN_Genome* create_rl_seed_genome(
    const RLEnvironmentSpec& spec, int32_t hidden_nodes, WeightRules* weight_rules,
    const RLEvaluationOptions& options = RLEvaluationOptions(), int32_t seed_node_type = LIF_NODE
);
void apply_rl_paper_genome_settings(
    RNN_Genome* genome, const RLEvaluationOptions& options, bool scale_current_weights = false
);
RLEvaluation evaluate_rl_genome(RNN_Genome* genome, const RLEvaluationOptions& options);
std::vector<RLTraceRow> trace_rl_episode(RNN_Genome* genome, const RLEvaluationOptions& options);
std::vector<double> decode_rl_action(
    RNN* rnn, const std::vector<double>& observation, int32_t number_outputs, const RLEvaluationOptions& options,
    std::vector<double>* raw_outputs = nullptr, std::vector<RNNNodeTraceRow>* neuron_trace = nullptr,
    int32_t env_step = -1, std::minstd_rand0* action_rng = nullptr
);
std::vector<RLTraceRow> trace_rl_episode(
    RNN_Genome* genome, const RLEvaluationOptions& options, std::vector<RNNNodeTraceRow>* neuron_trace
);

#endif
