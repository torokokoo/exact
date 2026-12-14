#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "exact_rl_tools/rl_evaluator.hxx"

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "Usage: evaluate_cartpole_coding genome coding_config model seed episodes\n";
        return 2;
    }
    try {
        std::ifstream file(argv[2]);
        if (!file) {
            throw std::runtime_error("Cannot open coding configuration");
        }
        std::map<std::string, std::string> config;
        for (std::string line; std::getline(file, line);) {
            auto pos = line.find('=');
            if (pos != std::string::npos) {
                config[line.substr(0, pos)] = line.substr(pos + 1);
            }
        }
        auto values = [&](const std::string& key) {
            std::istringstream in(config.at(key));
            std::vector<double> result;
            for (double x; in >> x;) {
                result.push_back(x);
            }
            return result;
        };
        RLEvaluationOptions options;
        options.environment_name = "cartpole";
        options.input_encoding = parse_rl_input_encoding(config.at("input_encoding"));
        options.action_decoder = parse_action_decoder(config.at("decoder"), RLActionDecoder::PAPER_SPIKE_COUNT);
        options.t_sim = std::stoi(config.at("t_sim"));
        options.seed = std::stoi(argv[4]);
        options.episodes = std::stoi(argv[5]);
        options.max_steps = 500;
        std::string model = argv[3];
        if (model != "izhikevich" && model != "lif_paper") {
            throw std::runtime_error("Unsupported node model");
        }
        options.input_node_type = model == "izhikevich" ? IZHIKEVICH_NODE : LIF_PAPER_NODE;
        auto& c = options.coding;
        c.bins = std::stoi(config.at("bins"));
        c.max_spikes = std::stoi(config.at("max_spikes"));
        c.outputs_per_action = std::stoi(config.at("outputs_per_action"));
        c.input_threshold = std::stod(config.at("input_threshold"));
        c.input_tau = std::stod(config.at("input_tau"));
        c.large_current = std::stod(config.at("large_current"));
        c.observation_min = values("observation_min");
        c.observation_max = values("observation_max");
        c.large_centers = values("large_centers");
        c.large_half_widths = values("large_half_widths");
        options.paper_input_weights = values("signed_input_weights");
        validate_snn_coding(options.input_encoding, c, 4, options.t_sim);
        if (options.seed < 0 || options.episodes <= 0) {
            throw std::runtime_error("Invalid seed or episode count");
        }
        RNN_Genome genome(argv[1]);
        genome.set_edge_weight_bound(0);
        genome.set_weights(genome.get_best_parameters());
        auto evaluation = evaluate_rl_genome(&genome, options);
        std::cout << std::setprecision(17) << evaluation.average_reward << ',' << evaluation.episode_best_reward << ','
                  << evaluation.episode_worst_reward << ',' << evaluation.total_steps << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
