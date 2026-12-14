#include <iomanip>
#include <iostream>
#include <string>

#include "exact_rl_tools/rl_evaluator.hxx"

int main(int argc, char** argv) {
    if (argc != 8) {
        std::cerr << "Usage: evaluate_cartpole_small genome seed episodes weight_x weight_xdot weight_theta "
                     "weight_thetadot\n";
        return 2;
    }
    RLEvaluationOptions options;
    options.environment_name = "cartpole";
    options.input_encoding = RLInputEncoding::PAPER_SMALL_SIGNED;
    options.action_decoder = RLActionDecoder::PAPER_SPIKE_COUNT;
    options.t_sim = 50;
    options.max_steps = 500;
    options.seed = std::stoi(argv[2]);
    options.episodes = std::stoi(argv[3]);
    if (options.episodes <= 0 || options.seed < 0) {
        return 2;
    }
    for (int i = 4; i < 8; ++i) {
        options.paper_input_weights.push_back(std::stod(argv[i]));
    }
    RNN_Genome genome(argv[1]);
    // Stored parameters must be applied after deserialization, without reclipping.
    genome.set_edge_weight_bound(0);
    genome.set_weights(genome.get_best_parameters());
    auto evaluation = evaluate_rl_genome(&genome, options);
    std::cout << std::setprecision(17) << evaluation.average_reward << ',' << evaluation.episode_best_reward << ','
              << evaluation.episode_worst_reward << ',' << evaluation.total_steps << '\n';
}
