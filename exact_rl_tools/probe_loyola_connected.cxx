#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "exact_rl_tools/rl_evaluator.hxx"
#include "rnn/izhikevich_node.hxx"
#include "rnn/rnn.hxx"
#include "rnn/rnn_edge.hxx"
#include "rnn/rnn_genome.hxx"
#include "rnn/rnn_node.hxx"

int main(int argc, char** argv) {
    if (argc != 6 || (std::string(argv[1]) != "passthrough" && std::string(argv[1]) != "spiking")) {
        std::cerr << "Usage: probe_loyola_connected passthrough|spiking x x_dot theta theta_dot\n";
        return 2;
    }
    bool spiking = std::string(argv[1]) == "spiking";
    std::vector<double> observation;
    for (int i = 2; i < 6; ++i) {
        observation.push_back(std::stod(argv[i]));
    }
    RLEvaluationOptions options;
    options.input_encoding = RLInputEncoding::PAPER_SMALL_SIGNED;
    options.action_decoder = RLActionDecoder::PAPER_SPIKE_COUNT;
    options.paper_input_weights = {110, 120, 130, 140};
    options.t_sim = 50;
    auto spec = get_rl_environment_spec("cartpole");
    auto input_names = get_rl_encoded_observation_names(spec, options);
    const double weights[2][8] = {
        { 1, .5,  1, .5, 8, 2, 1, 4},
        {.5,  1, .5,  1, 3, 5, 1, 8}
    };
    std::vector<RNN_Node_Interface*> nodes;
    std::vector<RNN_Edge*> edges;
    std::vector<RNN_Recurrent_Edge*> recurrent;
    for (int i = 0; i < 8; ++i) {
        if (spiking) {
            nodes.push_back(new Izhikevich_Node(i + 1, INPUT_LAYER, 0, input_names[i]));
        } else {
            nodes.push_back(new RNN_Node(i + 1, INPUT_LAYER, 0, INPUT_NODE_GP, input_names[i]));
        }
    }
    for (int i = 0; i < 2; ++i) {
        nodes.push_back(new Izhikevich_Node(i + 9, OUTPUT_LAYER, 1, spec.action_names[i]));
    }
    for (int output = 0; output < 2; ++output) {
        for (int input = 0; input < 8; ++input) {
            auto* edge = new RNN_Edge(1 + output * 8 + input, nodes[input], nodes[8 + output]);
            edge->set_weight(weights[output][input]);
            edges.push_back(edge);
        }
    }
    WeightRules rules;
    RNN_Genome genome(nodes, edges, recurrent, &rules);
    genome.set_parameter_names(input_names, spec.action_names);
    RNN* rnn = genome.get_rnn();
    std::vector<double> actual_weights;
    rnn->get_weights(actual_weights);
    if (actual_weights.size() < 16) {
        return 3;
    }
    for (int i = 0; i < 16; ++i) {
        if (std::abs(actual_weights[actual_weights.size() - 16 + i] - weights[i / 8][i % 8]) > 1e-12) {
            return 3;
        }
    }
    std::vector<double> scores;
    std::minstd_rand0 rng(7);
    auto action = decode_rl_action(rnn, observation, 2, options, &scores, nullptr, 0, &rng);
    std::cout << std::setprecision(17) << "time,node,signal,v,u,spike,g_exc,g_inh\n";
    for (int t = 0; t < 50; ++t) {
        for (int i = 0; i < 10; ++i) {
            auto* node = rnn->get_node(i);
            std::cout << t << ',' << i << ',' << node->output_values[t] << ',';
            if (i >= 8 || spiking) {
                auto* izh = static_cast<Izhikevich_Node*>(node);
                std::cout << izh->get_membrane_potential(t) << ',' << izh->get_recovery_variable(t) << ','
                          << izh->get_spike_output(t) << ',' << izh->get_excitatory_conductance(t) << ','
                          << izh->get_inhibitory_conductance(t);
            } else {
                std::cout << ",,,,";
            }
            std::cout << '\n';
        }
    }
    std::cout << "scores," << scores[0] << ',' << scores[1] << ',' << action[0] << '\n';
    delete rnn;
}
