#include <cmath>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "exact_rl_tools/rl_environment.hxx"
#include "exact_rl_tools/rl_evaluator.hxx"
#include "rnn/izhikevich_node.hxx"
#include "rnn/lif_paper_node.hxx"
#include "rnn/rnn_edge.hxx"
#include "rnn/rnn_node.hxx"
#include "rnn/rnn_node_interface.hxx"
#include "weights/weight_rules.hxx"

using std::cerr;
using std::cout;
using std::string;
using std::vector;

void fail(const string& message) {
    cerr << "FAILED: " << message << "\n";
    exit(1);
}

void require(bool condition, const string& message) {
    if (!condition) {
        fail(message);
    }
}

void require_close(double actual, double expected, const string& message, double tolerance = 1e-12) {
    if (std::fabs(actual - expected) > tolerance) {
        cerr << "FAILED: " << message << " actual=" << actual << " expected=" << expected << "\n";
        exit(1);
    }
}

void test_specs() {
    RLEnvironmentSpec cartpole = get_rl_environment_spec("CartPole-v1");
    require(cartpole.name == "cartpole", "CartPole-v1 normalizes to cartpole");
    require(cartpole.observation_names.size() == 4, "cartpole has four observations");
    require(cartpole.action_names.size() == 2, "cartpole has two actions");
    require(cartpole.default_decoder == RLActionDecoder::DISCRETE_ARGMAX, "cartpole uses discrete decoder");

    RLEnvironmentSpec pendulum = get_rl_environment_spec("Pendulum-v1");
    require(pendulum.name == "pendulum", "Pendulum-v1 normalizes to pendulum");
    require(pendulum.observation_names.size() == 3, "pendulum has three observations");
    require(pendulum.action_names.size() == 1, "pendulum has one action");
    require(pendulum.default_decoder == RLActionDecoder::CONTINUOUS_TANH, "pendulum uses continuous decoder");
    require(
        parse_action_decoder("paper_spike_count", RLActionDecoder::DISCRETE_ARGMAX)
            == RLActionDecoder::PAPER_SPIKE_COUNT,
        "paper_spike_count decoder parses"
    );
}

void test_cartpole_step() {
    std::unique_ptr<RLEnvironment> env = make_rl_environment("cartpole");
    vector<double> observation = env->reset(7);
    require(observation.size() == 4, "cartpole reset returns four observations");

    RLStepResult left = env->step({0.0});
    require(left.observation.size() == 4, "cartpole step returns four observations");
    require_close(left.reward, 1.0, "cartpole reward is one per nonterminal-style step");
}

void test_pendulum_step() {
    std::unique_ptr<RLEnvironment> env = make_rl_environment("pendulum");
    vector<double> observation = env->reset(7);
    require(observation.size() == 3, "pendulum reset returns Fourier observations");

    RLStepResult result = env->step({0.25});
    require(result.observation.size() == 3, "pendulum step returns Fourier observations");
    require(result.reward <= 0.0, "pendulum reward is negative cost");
}

void test_seed_genome_dimensions() {
    WeightRules weight_rules;
    RLEnvironmentSpec pendulum = get_rl_environment_spec("pendulum");
    RNN_Genome* genome = create_rl_seed_genome(pendulum, 3, &weight_rules);
    genome->initialize_randomly();
    require(genome->get_number_inputs() == 3, "pendulum seed genome has three inputs");
    require(genome->get_number_outputs() == 1, "pendulum seed genome has one output");
    require(genome->get_node_count(LIF_NODE) == 3, "seed genome has requested LIF nodes");
    delete genome;
}

void test_paper_small_encoding() {
    RLEnvironmentSpec cartpole = get_rl_environment_spec("cartpole");
    RLEvaluationOptions options;
    options.input_encoding = RLInputEncoding::PAPER_SMALL_SIGNED;
    options.paper_input_weights = {110.0, 120.0, 130.0, 140.0};

    vector<string> names = get_rl_encoded_observation_names(cartpole, options);
    require(names.size() == 8, "paper_small_signed doubles observation names");
    require(names[0] == "x_neg", "paper_small_signed negative name comes first");
    require(names[1] == "x_pos", "paper_small_signed positive name comes second");

    vector<double> encoded = encode_rl_observation({-0.5, 0.25, 0.0, 2.0}, options);
    require(encoded.size() == 8, "paper_small_signed doubles observation values");
    require_close(encoded[0], 55.0, "negative observation activates negative current");
    require_close(encoded[1], 0.0, "negative observation leaves positive current zero");
    require_close(encoded[2], 0.0, "positive observation leaves negative current zero");
    require_close(encoded[3], 30.0, "positive observation activates positive current");
    require_close(encoded[6], 0.0, "positive theta_dot leaves negative current zero");
    require_close(encoded[7], 280.0, "positive theta_dot applies feature weight");

    vector<double> weights_a = generate_paper_input_weights(4, 1337, 110.0, 150.0);
    vector<double> weights_b = generate_paper_input_weights(4, 1337, 110.0, 150.0);
    require(weights_a == weights_b, "paper input weights are reproducible from seed");
    for (double weight : weights_a) {
        require(weight >= 110.0 && weight <= 150.0, "paper input weight stays inside configured range");
    }
}

void test_paper_seed_genome_dimensions() {
    WeightRules weight_rules;
    RLEnvironmentSpec cartpole = get_rl_environment_spec("cartpole");
    RLEvaluationOptions options;
    options.input_encoding = RLInputEncoding::PAPER_SMALL_SIGNED;
    options.action_decoder = RLActionDecoder::PAPER_SPIKE_COUNT;
    options.t_sim = 50;
    options.paper_input_weights = generate_paper_input_weights(4, 1337, 110.0, 150.0);

    RNN_Genome* genome = create_rl_seed_genome(cartpole, 2, &weight_rules, options, LIF_PAPER_NODE);
    genome->initialize_randomly();
    require(genome->get_number_inputs() == 8, "paper seed genome has doubled inputs");
    require(genome->get_number_outputs() == 2, "paper seed genome keeps one output per action");
    require(genome->get_node_count(INPUT_NODE_GP) == 8, "paper seed genome uses identity current input nodes");
    require(genome->get_node_count(LIF_PAPER_NODE) == 4, "paper seed genome uses LIF paper hidden/output nodes");
    require(genome->get_number_weights() == 28, "paper seed genome has input biases plus hidden/output edges");
    delete genome;

    options.paper_direct_input_output = true;
    genome = create_rl_seed_genome(cartpole, 2, &weight_rules, options, LIF_PAPER_NODE);
    genome->initialize_randomly();
    require(genome->get_number_weights() == 44, "paper direct seed genome adds input-output edges");
    delete genome;
}

void test_paper_spike_count_tie_break() {
    WeightRules weight_rules;
    RLEnvironmentSpec cartpole = get_rl_environment_spec("cartpole");
    RLEvaluationOptions options;
    options.input_encoding = RLInputEncoding::PAPER_SMALL_SIGNED;
    options.action_decoder = RLActionDecoder::PAPER_SPIKE_COUNT;
    options.t_sim = 50;
    options.seed = 7;
    options.paper_input_weights = generate_paper_input_weights(4, 7, 110.0, 150.0);

    RNN_Genome* genome = create_rl_seed_genome(cartpole, 0, &weight_rules, options, LIF_PAPER_NODE);
    genome->initialize_randomly();
    RNN* rnn = genome->get_rnn();

    std::minstd_rand0 expected_rng(7);
    std::uniform_int_distribution<int32_t> expected_distribution(0, 1);
    int32_t expected_action = expected_distribution(expected_rng);

    std::minstd_rand0 action_rng(7);
    vector<double> action = decode_rl_action(rnn, {0.0, 0.0, 0.0, 0.0}, 2, options, nullptr, nullptr, 0, &action_rng);
    require(action.size() == 1, "paper spike-count decoder returns one discrete action");
    require((int32_t) action[0] == expected_action, "paper spike-count tie uses controlled RNG fallback");

    delete rnn;
    delete genome;
}

RNN_Genome* create_direct_paper_probe_genome(
    const RLEnvironmentSpec& spec, const RLEvaluationOptions& options, WeightRules* weight_rules, int32_t node_type,
    double action_0_weight, double action_1_weight, double edge_weight_bound
) {
    vector<RNN_Node_Interface*> nodes;
    vector<RNN_Edge*> edges;
    vector<RNN_Recurrent_Edge*> recurrent_edges;
    int32_t node_innovation = 0;
    int32_t edge_innovation = 0;

    vector<RNN_Node_Interface*> input_nodes;
    for (const auto& name : get_rl_encoded_observation_names(spec, options)) {
        RNN_Node_Interface* node = new RNN_Node(++node_innovation, INPUT_LAYER, 0.0, INPUT_NODE_GP, name);
        nodes.push_back(node);
        input_nodes.push_back(node);
    }

    vector<RNN_Node_Interface*> output_nodes;
    for (const auto& name : spec.action_names) {
        RNN_Node_Interface* node = nullptr;
        if (node_type == LIF_PAPER_NODE) {
            node = new LIF_Paper_Node(++node_innovation, OUTPUT_LAYER, 1.0, name);
        } else {
            node = new Izhikevich_Node(++node_innovation, OUTPUT_LAYER, 1.0, name);
        }
        nodes.push_back(node);
        output_nodes.push_back(node);
    }

    for (auto input_node : input_nodes) {
        RNN_Edge* edge = new RNN_Edge(++edge_innovation, input_node, output_nodes[0]);
        edges.push_back(edge);
    }
    for (auto input_node : input_nodes) {
        RNN_Edge* edge = new RNN_Edge(++edge_innovation, input_node, output_nodes[1]);
        edges.push_back(edge);
    }

    RNN_Genome* genome = new RNN_Genome(nodes, edges, recurrent_edges, weight_rules);
    genome->set_parameter_names(get_rl_encoded_observation_names(spec, options), spec.action_names);
    genome->set_edge_weight_bound(edge_weight_bound);

    vector<double> parameters;
    genome->get_weights(parameters);
    int32_t edge_offset = (int32_t) get_rl_encoded_observation_names(spec, options).size();
    for (int32_t i = edge_offset; i < edge_offset + 8; i++) {
        parameters[i] = action_0_weight;
    }
    for (int32_t i = edge_offset + 8; i < edge_offset + 16; i++) {
        parameters[i] = action_1_weight;
    }
    genome->set_weights(parameters);
    return genome;
}

void test_paper_spike_count_suprabound_weights_break_tie() {
    WeightRules weight_rules;
    RLEnvironmentSpec cartpole = get_rl_environment_spec("cartpole");
    RLEvaluationOptions options;
    options.input_encoding = RLInputEncoding::PAPER_SMALL_SIGNED;
    options.action_decoder = RLActionDecoder::PAPER_SPIKE_COUNT;
    options.t_sim = 50;
    options.seed = 7;
    options.paper_input_weights = {110.0, 120.0, 130.0, 140.0};

    vector<double> observation = {0.0, 0.0, 0.0, 2.0};
    for (int32_t node_type : {LIF_PAPER_NODE, IZHIKEVICH_NODE}) {
        RNN_Genome* genome =
            create_direct_paper_probe_genome(cartpole, options, &weight_rules, node_type, 100.0, -100.0, 100.0);
        RNN* rnn = genome->get_rnn();
        vector<double> raw_outputs;
        std::minstd_rand0 action_rng(7);
        vector<double> action = decode_rl_action(rnn, observation, 2, options, &raw_outputs, nullptr, 0, &action_rng);
        require(raw_outputs.size() == 2, "forced paper probe returns two spike counts");
        require(raw_outputs[0] > raw_outputs[1], "suprabound forced weights break paper spike-count tie");
        require((int32_t) action[0] == 0, "suprabound forced weights choose action_0");
        delete rnn;
        delete genome;
    }
}

void test_configurable_edge_weight_bound() {
    WeightRules weight_rules;
    RLEnvironmentSpec cartpole = get_rl_environment_spec("cartpole");
    RLEvaluationOptions options;
    options.input_encoding = RLInputEncoding::PAPER_SMALL_SIGNED;
    options.action_decoder = RLActionDecoder::PAPER_SPIKE_COUNT;
    options.t_sim = 50;
    options.seed = 7;
    options.paper_input_weights = {110.0, 120.0, 130.0, 140.0};

    RNN_Genome* clipped_genome =
        create_direct_paper_probe_genome(cartpole, options, &weight_rules, LIF_PAPER_NODE, 100.0, -100.0, 10.0);
    vector<double> clipped_parameters;
    clipped_genome->get_weights(clipped_parameters);
    require_close(clipped_parameters[8], 10.0, "default-like paper edge bound clips positive edge weights");
    require_close(clipped_parameters[16], -10.0, "default-like paper edge bound clips negative edge weights");
    delete clipped_genome;

    RNN_Genome* widened_genome =
        create_direct_paper_probe_genome(cartpole, options, &weight_rules, LIF_PAPER_NODE, 100.0, -100.0, 100.0);
    vector<double> widened_parameters;
    widened_genome->get_weights(widened_parameters);
    require_close(widened_parameters[8], 100.0, "widened paper edge bound preserves positive edge weights");
    require_close(widened_parameters[16], -100.0, "widened paper edge bound preserves negative edge weights");
    delete widened_genome;

    options.paper_edge_weight_bound = 100.0;
    options.paper_edge_weight_scale = 20.0;
    RNN_Genome* scaled_genome =
        create_direct_paper_probe_genome(cartpole, options, &weight_rules, LIF_PAPER_NODE, 1.0, -1.0, 100.0);
    apply_rl_paper_genome_settings(scaled_genome, options, true);
    vector<double> scaled_parameters;
    scaled_genome->get_weights(scaled_parameters);
    require_close(scaled_parameters[8], 20.0, "paper edge weight scale applies to small generated weights");
    require_close(scaled_parameters[16], -20.0, "paper edge weight scale applies to small negative generated weights");
    apply_rl_paper_genome_settings(scaled_genome, options, true);
    scaled_genome->get_weights(scaled_parameters);
    require_close(scaled_parameters[8], 20.0, "paper edge weight scale is not repeatedly applied");
    delete scaled_genome;
}

int main(int argc, char** argv) {
    if (argc == 2 && string(argv[1]) == "--cartpole-trace") {
        cout << std::setprecision(17);
        for (int seed : {7, 42, 1337}) {
            auto env = make_rl_environment("cartpole");
            auto state = env->reset(seed);
            cout << "reset," << seed;
            for (double value : state) cout << "," << value;
            cout << "\n";
            for (int step = 0; step < 500; ++step) {
                int action = seed == 7 ? 0 : (state[2] + 0.25 * state[3] > 0 ? 1 : 0);
                auto result = env->step({double(action)});
                cout << "step," << action << "," << result.reward << "," << result.terminated;
                for (double value : result.observation) cout << "," << value;
                cout << "\n";
                state = result.observation;
                if (result.terminated) break;
            }
        }
        return 0;
    }
    cout << "test_specs\n";
    cout.flush();
    test_specs();
    cout << "test_cartpole_step\n";
    cout.flush();
    test_cartpole_step();
    cout << "test_pendulum_step\n";
    cout.flush();
    test_pendulum_step();
    cout << "test_seed_genome_dimensions\n";
    cout.flush();
    test_seed_genome_dimensions();
    cout << "test_paper_small_encoding\n";
    cout.flush();
    test_paper_small_encoding();
    cout << "test_paper_seed_genome_dimensions\n";
    cout.flush();
    test_paper_seed_genome_dimensions();
    cout << "test_paper_spike_count_tie_break\n";
    cout.flush();
    test_paper_spike_count_tie_break();
    cout << "test_paper_spike_count_suprabound_weights_break_tie\n";
    cout.flush();
    test_paper_spike_count_suprabound_weights_break_tie();
    cout << "test_configurable_edge_weight_bound\n";
    cout.flush();
    test_configurable_edge_weight_bound();
    cout << "ALL RL TOOLS ENVIRONMENT TESTS PASSED\n";
    return 0;
}
