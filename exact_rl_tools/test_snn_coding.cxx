#include <cmath>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "rl_evaluator.hxx"
#include "rnn/izhikevich_node.hxx"
#include "rnn/lif_paper_node.hxx"
#include "snn_coding.hxx"

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}
template <class F>
void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "invalid configuration accepted");
}
double count(const SNNMatrix& a) {
    double s = 0;
    for (const auto& row : a) {
        for (double v : row) {
            s += v;
        }
    }
    return s;
}
int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--large-trace") {
        std::vector<double> observations(4), centers(20), widths(20);
        for (double& x : observations) std::cin >> x;
        for (double& x : centers) std::cin >> x;
        for (double& x : widths) std::cin >> x;
        SNNCodingOptions options;
        for (int i = 0; i < 4; ++i) {
            options.large_centers.insert(options.large_centers.end(), centers.begin(), centers.end());
            options.large_half_widths.insert(options.large_half_widths.end(), widths.begin(), widths.end());
        }
        std::minstd_rand0 rng(1);
        auto currents = encode_snn_input(
            observations, RLInputEncoding::LOYOLA_LARGE_MULTI_SPIKE, options, 50, LIF_PAPER_NODE, rng
        );
        for (size_t i = 0; i < currents.size(); ++i) {
            std::cout << (i ? "," : "") << currents[i][0];
        }
        std::cout << '\n';
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--signed-trace") {
        RLEvaluationOptions options;
        options.input_encoding = RLInputEncoding::PAPER_SMALL_SIGNED;
        options.paper_input_weights = {110, 120, 130, 140};
        auto values = encode_rl_observation({-0.5, 0.25, 0, 2}, options);
        std::cout << std::setprecision(17);
        for (size_t i = 0; i < values.size(); ++i) {
            std::cout << (i ? "," : "") << values[i];
        }
        std::cout << '\n';
        return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--current-trace") {
        const double current = std::stod(argv[2]);
        LIF_Paper_Node lif(1, INPUT_LAYER, 0.0, "input");
        Izhikevich_Node izh(2, INPUT_LAYER, 0.0, "input");
        lif.reset(50);
        izh.reset(50);
        lif.total_inputs = izh.total_inputs = 1;
        std::cout << std::setprecision(17);
        for (int t = 0; t < 50; ++t) {
            lif.input_fired(t, current);
            izh.input_fired(t, current);
            std::cout << t << ',' << lif.get_membrane_potential(t) << ',' << lif.get_spike_output(t) << ','
                      << izh.get_membrane_potential(t) << ',' << izh.get_spike_output(t) << ','
                      << izh.get_recovery_variable(t) << '\n';
        }
        return 0;
    }
    SNNCodingOptions o;
    o.observation_min = {0};
    o.observation_max = {1};
    std::minstd_rand0 rng(12), rng2(12);
    auto encode = [&](double x, RLInputEncoding e) { return encode_snn_input({x}, e, o, 10, LIF_PAPER_NODE, rng); };
    check(
        parse_rl_input_encoding("paper_small_signed") == parse_rl_input_encoding("loyola_signed_current"), "input alias"
    );
    check(
        parse_action_decoder("loyola_spike_count", RLActionDecoder::DISCRETE_ARGMAX)
            == RLActionDecoder::PAPER_SPIKE_COUNT,
        "output alias"
    );
    check(encode(0, RLInputEncoding::LOYOLA_INTERVAL_SINGLE_SPIKE)[0][0] == 1, "first bin");
    check(encode(0.2, RLInputEncoding::LOYOLA_INTERVAL_SINGLE_SPIKE)[1][0] == 1, "bin boundary");
    check(encode(1, RLInputEncoding::LOYOLA_INTERVAL_SINGLE_SPIKE)[4][0] == 1, "last bin");
    check(count(encode(0.7, RLInputEncoding::LOYOLA_INTERVAL_SINGLE_SPIKE)) == 1, "one spike");
    check(encode(1, RLInputEncoding::LOYOLA_TEMPORAL_LATENCY)[0][9] == 1, "latency endpoint");
    check(encode(0, RLInputEncoding::LOYOLA_TEMPORAL_LATENCY)[0][0] == 1, "latency start");
    check(count(encode(0.1, RLInputEncoding::SCHUMAN_BINNING_SPIKE_TRAIN)) == 3, "hierarchical residual count");
    check(count(encode(1, RLInputEncoding::SCHUMAN_BINNING_SPIKE_TRAIN)) == 5, "maximum count");
    check(count(encode(0, RLInputEncoding::ESSER_STOCHASTIC_RATE)) == 0, "Bernoulli zero");
    check(count(encode(1, RLInputEncoding::ESSER_STOCHASTIC_RATE)) == 10, "Bernoulli one");
    std::minstd_rand0 r1(5), r2(5);
    check(
        encode_snn_input({0.5}, RLInputEncoding::ESSER_STOCHASTIC_RATE, o, 100, LIF_PAPER_NODE, r1)
            == encode_snn_input({0.5}, RLInputEncoding::ESSER_STOCHASTIC_RATE, o, 100, LIF_PAPER_NODE, r2),
        "Bernoulli reproducibility"
    );
    check(count(encode(0.2, RLInputEncoding::CRAMER_INVERSE_LATENCY)) == 0, "threshold silence");
    check(count(encode(0.201, RLInputEncoding::CRAMER_INVERSE_LATENCY)) == 0, "late spike silence");
    auto inverse = encode(1, RLInputEncoding::CRAMER_INVERSE_LATENCY);
    check(inverse[0][2] == 1, "inverse analytic latency");
    SNNCodingOptions gaussian, gaussian2;
    generate_snn_large_intervals(gaussian, {0.5}, {0.2}, {0.1}, 7);
    generate_snn_large_intervals(gaussian2, {0.5}, {0.2}, {0.1}, 7);
    check(
        gaussian.large_centers == gaussian2.large_centers && gaussian.large_centers.size() == 20,
        "Gaussian interval reproducibility"
    );
    o.large_centers.assign(20, 0.5);
    o.large_half_widths.assign(20, 0.1);
    check(count(encode(0, RLInputEncoding::LOYOLA_LARGE_SINGLE_SPIKE)) == 0, "inactive intervals");
    check(count(encode(0.5, RLInputEncoding::LOYOLA_LARGE_SINGLE_SPIKE)) == 20, "overlapping intervals");
    check(count(encode(0.5, RLInputEncoding::LOYOLA_LARGE_MULTI_SPIKE)) == 20 * 10 * 75, "LIF current");
    check(
        count(encode_snn_input({0.5}, RLInputEncoding::LOYOLA_LARGE_MULTI_SPIKE, o, 10, IZHIKEVICH_NODE, rng))
            == 20 * 10 * 20,
        "Izhikevich current"
    );
    auto scores = snn_action_scores(
        {
            {1, 0},
            {0, 1},
            {1, 0},
            {0, 0}
    },
        RLActionDecoder::PAPER_SPIKE_COUNT, 2
    );
    check(scores == std::vector<double>({2, 1}), "population count");
    check(
        snn_action_scores(
            {
                {0, 1},
                {1, 0}
    },
            RLActionDecoder::LOYOLA_FIRST_SPIKE, 1
        ) == std::vector<double>({-1, 0}),
        "first spike"
    );
    check(
        snn_action_scores(
            {
                {-65, -30},
                {-10, -60}
    },
            RLActionDecoder::CRAMER_MAX_MEMBRANE_POTENTIAL, 1
        ) == std::vector<double>({-30, -10}),
        "negative potential maxima"
    );
    for (int i = 0; i < 100; ++i) {
        check(select_snn_action({4, 0, 4}, rng) != 1, "tie chose nonmaximal action");
    }
    r1.seed(5);
    r2.seed(5);
    auto silent = snn_action_scores(
        {
            {0, 0},
            {0, 0}
    },
        RLActionDecoder::LOYOLA_FIRST_SPIKE, 1
    );
    check(select_snn_action(silent, r1) == select_snn_action(silent, r2), "silent fallback reproducibility");
    rejects([&] {
        auto bad = o;
        bad.observation_max = {0};
        validate_snn_coding(RLInputEncoding::ESSER_STOCHASTIC_RATE, bad, 1, 10);
    });
    rejects([&] {
        auto bad = o;
        bad.max_spikes = 11;
        validate_snn_coding(RLInputEncoding::SCHUMAN_BINNING_SPIKE_TRAIN, bad, 1, 10);
    });
    rejects([&] {
        auto bad = o;
        bad.observation_max = {std::numeric_limits<double>::infinity()};
        validate_snn_coding(RLInputEncoding::ESSER_STOCHASTIC_RATE, bad, 1, 10);
    });
    rejects([&] { encode(std::numeric_limits<double>::quiet_NaN(), RLInputEncoding::LOYOLA_TEMPORAL_LATENCY); });
    rejects([&] { encode(-1, RLInputEncoding::LOYOLA_TEMPORAL_LATENCY); });
    rejects([&] {
        snn_action_scores(
            {
                {0},
                {1, 0}
        },
            RLActionDecoder::PAPER_SPIKE_COUNT, 1
        );
    });
    // Integrated simulations: all encoders/readouts, both paper neuron models, two output neurons per action.
    WeightRules weights;
    for (int model : {LIF_NODE, LIF_PAPER_NODE, IZHIKEVICH_NODE}) {
        for (int e = 2; e <= 8; ++e) {
            if (model == LIF_NODE && e == static_cast<int>(RLInputEncoding::LOYOLA_LARGE_MULTI_SPIKE)) {
                continue;
            }
            for (auto d :
                 {RLActionDecoder::PAPER_SPIKE_COUNT, RLActionDecoder::LOYOLA_FIRST_SPIKE,
                  RLActionDecoder::CRAMER_MAX_MEMBRANE_POTENTIAL}) {
                RLEvaluationOptions options;
                options.t_sim = 10;
                options.episodes = 1;
                options.max_steps = 2;
                options.input_encoding = static_cast<RLInputEncoding>(e);
                options.action_decoder = d;
                options.input_node_type = model;
                options.coding = o;
                options.coding.outputs_per_action = 2;
                options.coding.observation_min.assign(4, -10);
                options.coding.observation_max.assign(4, 10);
                options.coding.large_centers.assign(80, 0.5);
                options.coding.large_half_widths.assign(80, 0.5);
                auto* genome = create_rl_seed_genome(get_rl_environment_spec("cartpole"), 2, &weights, options, model);
                genome->initialize_randomly();
                check(genome->get_number_outputs() == 4, "genome output population");
                auto result = evaluate_rl_genome(genome, options);
                auto trace = trace_rl_episode(genome, options);
                check(result.total_steps == 2 && trace.size() == 2, "integration rollout");
                check(trace[0].action == trace_rl_episode(genome, options)[0].action, "trace determinism");
                if (e == 2 && d == RLActionDecoder::PAPER_SPIKE_COUNT) {
                    std::stringstream binary;
                    genome->write_to_stream(binary);
                    RNN_Genome restored(binary);
                    check(
                        restored.get_output_parameter_names() == genome->get_output_parameter_names(),
                        "population names survive serialization"
                    );
                    check(
                        trace_rl_episode(&restored, options)[0].action == trace[0].action, "serialized policy readout"
                    );
                }
                delete genome;
            }
        }
    }
    LIF_Paper_Node lif(1, INPUT_LAYER, 0.0, "input");
    lif.reset(1);
    lif.total_inputs = 1;
    lif.input_fired(0, 75);
    check(lif.get_pre_reset_potential(0) > lif.get_membrane_potential(0), "pre-reset potential preserved");
    std::cout << "SNN coding tests passed\n";
}
