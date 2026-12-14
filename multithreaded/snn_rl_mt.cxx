#include <algorithm>
#include <cctype>
#include <chrono>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common/arguments.hxx"
#include "common/log.hxx"
#include "common/process_arguments.hxx"
#include "exact_rl_tools/rl_environment.hxx"
#include "exact_rl_tools/rl_evaluator.hxx"
#include "exact_rl_tools/rl_local_search.hxx"
#include "examm/examm.hxx"
#include "rnn/rnn_genome.hxx"
#include "weights/weight_rules.hxx"

using std::lock_guard;
using std::mutex;
using std::ofstream;
using std::string;
using std::thread;
using std::to_string;
using std::vector;

mutex examm_mutex;
mutex log_mutex;

vector<string> arguments;

EXAMM* examm;
ofstream rl_log_file;

string output_directory;
RLEvaluationOptions rl_options;
RLLocalSearchOptions local_search_options;
RLEnvironmentSpec rl_spec;
int32_t number_threads = 1;
int32_t evaluated_genomes = 0;
int32_t dispatched_genomes = 0;
int32_t candidate_budget = 0;
int32_t evolution_seed = 0;
int32_t rl_seed_hidden_nodes = 4;
bool rl_write_trace = true;
bool rl_write_neuron_trace = true;
double global_best_reward = -1.0e300;

void write_rl_log_header() {
    ofstream config(output_directory + "/snn_coding_config.txt");
    config.precision(17);
    config << "input_encoding=" << rl_input_encoding_name(rl_options.input_encoding)
           << "\ndecoder=" << action_decoder_name(rl_options.action_decoder) << "\nseed=" << rl_options.seed
           << "\nevolution_seed=" << evolution_seed << "\ncandidate_budget=" << candidate_budget
           << "\nthreads=" << number_threads
           << "\nt_sim=" << rl_options.t_sim << "\nstep_ms=1\nbins=" << rl_options.coding.bins
           << "\nmax_spikes=" << rl_options.coding.max_spikes
           << "\noutputs_per_action=" << rl_options.coding.outputs_per_action
           << "\ninput_threshold=" << rl_options.coding.input_threshold << "\ninput_tau=" << rl_options.coding.input_tau
           << "\nlarge_current="
           << (rl_options.coding.large_current > 0 ? rl_options.coding.large_current
                                                   : (rl_options.input_node_type == IZHIKEVICH_NODE ? 20 : 75))
           << "\n";
    auto write_values = [&](const string& key, const vector<double>& values) {
        config << key << "=";
        for (double v : values) {
            config << v << " ";
        }
        config << "\n";
    };
    write_values("observation_min", rl_options.coding.observation_min);
    write_values("observation_max", rl_options.coding.observation_max);
    write_values("large_centers", rl_options.coding.large_centers);
    write_values("large_half_widths", rl_options.coding.large_half_widths);
    write_values("signed_input_weights", rl_options.paper_input_weights);
    rl_log_file.open(output_directory + "/rl_fitness_log.csv");
    rl_log_file << "evaluated_genomes,generation_id,thread_id,env,decoder,seed,episodes,avg_reward,"
                   "input_encoding,input_weight_min,input_weight_max,paper_edge_weight_bound,paper_edge_weight_scale,"
                   "paper_direct_input_output,"
                   "episode_best_reward,episode_worst_reward,evaluation_best_reward,evaluation_mean_reward,"
                   "evaluation_worst_reward,best_avg_reward,fitness,steps_total,enabled_nodes,enabled_lif_nodes,"
                   "enabled_lif_paper_nodes,enabled_izhikevich_nodes,enabled_edges,enabled_recurrent_edges,"
                   "evaluation_ms,local_search_method,local_search_iterations,initial_avg_reward,"
                   "local_search_evaluations,local_search_ms,local_search_improved,inserted\n";
    rl_log_file.flush();
}

void write_rl_log_row(
    int32_t row, RNN_Genome* genome, int32_t thread_id, const RLLocalSearchResult& local_search_result, double fitness,
    bool inserted
) {
    const RLEvaluation& evaluation = local_search_result.final_evaluation;
    rl_log_file << row << "," << genome->get_generation_id() << "," << thread_id << "," << rl_spec.name << ","
                << action_decoder_name(rl_options.action_decoder) << "," << rl_options.seed << ","
                << rl_options.episodes << "," << evaluation.average_reward << ","
                << rl_input_encoding_name(rl_options.input_encoding) << "," << rl_options.paper_input_weight_min << ","
                << rl_options.paper_input_weight_max << "," << rl_options.paper_edge_weight_bound << ","
                << rl_options.paper_edge_weight_scale << "," << (rl_options.paper_direct_input_output ? 1 : 0) << ","
                << evaluation.episode_best_reward << "," << evaluation.episode_worst_reward << ","
                << local_search_result.best_evaluation_reward << "," << local_search_result.mean_evaluation_reward
                << "," << local_search_result.worst_evaluation_reward << "," << global_best_reward << "," << fitness
                << "," << evaluation.total_steps << "," << genome->get_enabled_node_count() << ","
                << genome->get_all_enabled_node_count(LIF_NODE) << ","
                << genome->get_all_enabled_node_count(LIF_PAPER_NODE) << ","
                << genome->get_all_enabled_node_count(IZHIKEVICH_NODE) << "," << genome->get_enabled_edge_count() << ","
                << genome->get_enabled_recurrent_edge_count() << "," << evaluation.evaluation_milliseconds << ","
                << rl_local_search_method_name(local_search_options.method) << "," << local_search_options.iterations
                << "," << local_search_result.initial_evaluation.average_reward << ","
                << local_search_result.evaluations << "," << local_search_result.local_search_milliseconds << ","
                << (local_search_result.improved ? 1 : 0) << "," << (inserted ? 1 : 0) << "\n";
    rl_log_file.flush();
}

void snn_rl_thread(int32_t id) {
    while (true) {
        examm_mutex.lock();
        Log::set_id("main");
        RNN_Genome* genome = nullptr;
        if (candidate_budget <= 0 || dispatched_genomes < candidate_budget) {
            genome = examm->generate_genome();
            if (genome != nullptr) {
                ++dispatched_genomes;
            }
        }
        examm_mutex.unlock();

        if (genome == NULL) {
            break;
        }
        apply_rl_paper_genome_settings(genome, rl_options, true);

        string log_id = "rl_genome_" + to_string(genome->get_generation_id()) + "_thread_" + to_string(id);
        Log::set_id(log_id);
        RLLocalSearchResult local_search_result = run_rl_local_search(genome, rl_options, local_search_options);
        RLEvaluation evaluation = local_search_result.final_evaluation;
        double fitness = -evaluation.average_reward;
        genome->record_external_evaluation(
            fitness, evaluation.average_reward, local_search_result.local_search_milliseconds
        );
        Log::info(
            "generation %d env: %s avg_reward: %lf initial_reward: %lf fitness: %lf steps: %d local_search: %s "
            "evals: %d improved: %d\n",
            genome->get_generation_id(), rl_spec.name.c_str(), evaluation.average_reward,
            local_search_result.initial_evaluation.average_reward, fitness, evaluation.total_steps,
            rl_local_search_method_name(local_search_options.method).c_str(), local_search_result.evaluations,
            local_search_result.improved ? 1 : 0
        );
        Log::release_id(log_id);

        examm_mutex.lock();
        Log::set_id("main");
        bool inserted = examm->insert_genome(genome);
        examm_mutex.unlock();

        lock_guard<mutex> guard(log_mutex);
        evaluated_genomes++;
        global_best_reward = std::max(global_best_reward, evaluation.average_reward);
        write_rl_log_row(evaluated_genomes, genome, id, local_search_result, fitness, inserted);

        delete genome;
    }
}

void write_best_episode_trace(RNN_Genome* genome) {
    if (genome == NULL) {
        return;
    }

    ofstream trace(output_directory + "/best_episode_trace.csv");
    trace << "step";
    for (const auto& name : rl_spec.observation_names) {
        trace << "," << name;
    }
    for (const auto& name : rl_spec.action_names) {
        trace << ",raw_" << name;
    }
    if (rl_options.action_decoder == RLActionDecoder::DISCRETE_ARGMAX || is_spike_decoder(rl_options.action_decoder)) {
        trace << ",decoded_action";
    } else {
        for (const auto& name : rl_spec.action_names) {
            trace << ",decoded_" << name;
        }
    }
    trace << ",reward,terminated\n";

    vector<RLTraceRow> rows = trace_rl_episode(genome, rl_options);
    for (const auto& row : rows) {
        trace << row.step;
        for (double value : row.observation) {
            trace << "," << value;
        }
        for (double value : row.raw_action_output) {
            trace << "," << value;
        }
        for (double value : row.action) {
            trace << "," << value;
        }
        trace << "," << row.reward << "," << (row.terminated ? 1 : 0) << "\n";
    }
}

void write_best_neuron_trace(RNN_Genome* genome) {
    if (genome == NULL) {
        return;
    }

    vector<RNNNodeTraceRow> rows;
    trace_rl_episode(genome, rl_options, &rows);

    ofstream trace(output_directory + "/best_neuron_trace.csv");
    trace
        << "env_step,sim_step,node_innovation,node_type,layer_type,input_current,membrane_potential,recovery_variable,"
           "spike_output,"
           "output_value\n";
    for (const auto& row : rows) {
        trace << row.env_step << "," << row.sim_step << "," << row.node_innovation << "," << NODE_TYPES[row.node_type]
              << "," << row.layer_type << "," << row.input_current << "," << row.membrane_potential << ","
              << row.recovery_variable << "," << row.spike_output << "," << row.output_value << "\n";
    }
}

void append_argument_if_missing(const string& argument, const string& value) {
    if (!argument_exists(arguments, argument)) {
        arguments.push_back(argument);
        arguments.push_back(value);
    }
}

void get_bool_argument(const string& argument, bool& result) {
    string value;
    if (!get_argument(arguments, argument, false, value)) {
        return;
    }

    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return std::tolower(c); });
    if (value == "true" || value == "1" || value == "yes") {
        result = true;
    } else if (value == "false" || value == "0" || value == "no") {
        result = false;
    } else {
        Log::fatal("%s must be true/false, 1/0, or yes/no.\n", argument.c_str());
        exit(1);
    }
}

int main(int argc, char** argv) {
    arguments = vector<string>(argv, argv + argc);

    append_argument_if_missing("--speciation_method", "island");
    append_argument_if_missing("--bp_iterations", "0");
    append_argument_if_missing("--possible_node_types", "lif");
    append_argument_if_missing("--max_recurrent_depth", "1");

    Log::initialize(arguments);
    Log::set_id("main");

    get_argument(arguments, "--number_threads", true, number_threads);
    get_argument(arguments, "--output_directory", true, output_directory);
    get_argument(arguments, "--rl_environment", false, rl_options.environment_name);
    get_argument(arguments, "--rl_episodes", false, rl_options.episodes);
    get_argument(arguments, "--rl_t_sim", false, rl_options.t_sim);
    get_argument(arguments, "--rl_max_steps", false, rl_options.max_steps);
    get_argument(arguments, "--rl_seed", false, rl_options.seed);
    evolution_seed = rl_options.seed;
    get_argument(arguments, "--rl_evolution_seed", false, evolution_seed);
    if (evolution_seed < 0) {
        Log::fatal("--rl_evolution_seed must be nonnegative.\n");
        exit(1);
    }
    get_bool_argument("--rl_write_trace", rl_write_trace);
    get_bool_argument("--rl_write_neuron_trace", rl_write_neuron_trace);
    get_argument(arguments, "--rl_seed_hidden_nodes", false, rl_seed_hidden_nodes);
    get_argument(arguments, "--rl_observation_clip", false, rl_options.observation_clip);
    get_argument(arguments, "--rl_paper_edge_weight_bound", false, rl_options.paper_edge_weight_bound);
    get_argument(arguments, "--rl_paper_edge_weight_scale", false, rl_options.paper_edge_weight_scale);
    get_bool_argument("--rl_paper_direct_input_output", rl_options.paper_direct_input_output);
    string input_encoding;
    if (!get_argument(arguments, "--rl_input_encoding", false, input_encoding)) {
        Log::fatal(
            "--rl_input_encoding is required. Use direct, loyola_signed_current, loyola_interval_single_spike, "
            "loyola_temporal_latency, schuman_binning_spike_train, loyola_large_single_spike, "
            "loyola_large_multi_spike, esser_stochastic_rate, or cramer_inverse_latency.\n"
        );
        exit(1);
    }
    rl_options.input_encoding = parse_rl_input_encoding(input_encoding);
    string local_search_method;
    get_argument(arguments, "--rl_local_search", false, local_search_method);
    local_search_options.method = parse_rl_local_search_method(local_search_method);
    get_argument(arguments, "--rl_local_search_iterations", false, local_search_options.iterations);
    get_argument(arguments, "--rl_local_search_step", false, local_search_options.step);
    get_argument(arguments, "--rl_local_search_perturbation", false, local_search_options.perturbation);
    local_search_options.seed = rl_options.seed;
    get_argument(arguments, "--rl_local_search_seed", false, local_search_options.seed);
    string action_decoder;
    get_argument(arguments, "--rl_action_decoder", false, action_decoder);
    vector<string> possible_node_type_strings;
    get_argument_vector(arguments, "--possible_node_types", false, possible_node_type_strings);

    rl_spec = get_rl_environment_spec(rl_options.environment_name);
    rl_options.environment_name = rl_spec.name;
    rl_options.action_decoder = parse_action_decoder(action_decoder, rl_spec.default_decoder);
    auto& coding = rl_options.coding;
    get_argument(arguments, "--rl_encoding_bins", false, coding.bins);
    get_argument(arguments, "--rl_encoding_max_spikes", false, coding.max_spikes);
    get_argument(arguments, "--rl_outputs_per_action", false, coding.outputs_per_action);
    get_argument(arguments, "--rl_input_threshold", false, coding.input_threshold);
    get_argument(arguments, "--rl_input_tau", false, coding.input_tau);
    get_argument(arguments, "--rl_large_current", false, coding.large_current);
    get_argument_vector(arguments, "--rl_observation_min", false, coding.observation_min);
    get_argument_vector(arguments, "--rl_observation_max", false, coding.observation_max);
    get_argument_vector(arguments, "--rl_large_centers", false, coding.large_centers);
    get_argument_vector(arguments, "--rl_large_half_widths", false, coding.large_half_widths);
    vector<double> large_means, large_stddevs, large_widths;
    get_argument_vector(arguments, "--rl_large_mean", false, large_means);
    get_argument_vector(arguments, "--rl_large_stddev", false, large_stddevs);
    get_argument_vector(arguments, "--rl_large_half_width", false, large_widths);
    if (!large_means.empty() || !large_stddevs.empty() || !large_widths.empty()) {
        generate_snn_large_intervals(coding, large_means, large_stddevs, large_widths, rl_options.seed);
    }
    validate_snn_coding(rl_options.input_encoding, coding, rl_spec.observation_names.size(), rl_options.t_sim);
    if (is_spike_decoder(rl_options.action_decoder) && rl_spec.default_decoder != RLActionDecoder::DISCRETE_ARGMAX) {
        Log::fatal("SNN discrete decoders require a discrete-action environment.\n");
        exit(1);
    }
    if (!is_spike_decoder(rl_options.action_decoder) && coding.outputs_per_action != 1) {
        Log::fatal("Output populations require an SNN discrete decoder.\n");
        exit(1);
    }

    if (possible_node_type_strings.size() == 0) {
        Log::fatal("--possible_node_types must contain at least one node type.\n");
        exit(1);
    }
    string seed_node_type_string = possible_node_type_strings[0];
    int32_t seed_node_type = node_type_from_string(seed_node_type_string);
    rl_options.input_node_type = seed_node_type;
    if (is_spike_decoder(rl_options.action_decoder)
        || rl_options.input_encoding == RLInputEncoding::LOYOLA_LARGE_MULTI_SPIKE) {
        if (seed_node_type != LIF_NODE && seed_node_type != LIF_PAPER_NODE && seed_node_type != IZHIKEVICH_NODE) {
            Log::fatal("SNN readouts require lif, lif_paper or izhikevich output nodes.\n");
            exit(1);
        }
    }
    if (rl_options.input_encoding == RLInputEncoding::LOYOLA_LARGE_MULTI_SPIKE && seed_node_type == LIF_NODE) {
        Log::fatal("Large current encoding requires lif_paper or izhikevich input neurons.\n");
        exit(1);
    }
    if (rl_options.input_encoding == RLInputEncoding::PAPER_SMALL_SIGNED) {
        if (possible_node_type_strings.size() != 1) {
            Log::fatal(
                "paper_small_signed requires exactly one --possible_node_types entry: lif_paper or izhikevich.\n"
            );
            exit(1);
        }
        if (seed_node_type != LIF_PAPER_NODE && seed_node_type != IZHIKEVICH_NODE) {
            Log::fatal("paper_small_signed requires --possible_node_types lif_paper or izhikevich.\n");
            exit(1);
        }
        rl_options.paper_input_weights = generate_paper_input_weights(
            (int32_t) rl_spec.observation_names.size(), rl_options.seed, rl_options.paper_input_weight_min,
            rl_options.paper_input_weight_max
        );
    } else if (rl_options.paper_direct_input_output) {
        Log::fatal("--rl_paper_direct_input_output requires --rl_input_encoding paper_small_signed.\n");
        exit(1);
    }

    if (rl_options.episodes <= 0 || rl_options.t_sim <= 0) {
        Log::fatal("--rl_episodes and --rl_t_sim must be > 0.\n");
        exit(1);
    }
    if (rl_seed_hidden_nodes <= 0) {
        Log::fatal("--rl_seed_hidden_nodes must be > 0.\n");
        exit(1);
    }
    if (local_search_options.iterations < 0) {
        Log::fatal("--rl_local_search_iterations must be >= 0.\n");
        exit(1);
    }
    if (local_search_options.step < 0.0) {
        Log::fatal("--rl_local_search_step must be >= 0.\n");
        exit(1);
    }
    if (local_search_options.perturbation < 0.0) {
        Log::fatal("--rl_local_search_perturbation must be >= 0.\n");
        exit(1);
    }
    if (rl_options.paper_edge_weight_bound < 0.0) {
        Log::fatal("--rl_paper_edge_weight_bound must be >= 0. Use 0 to disable edge weight clipping.\n");
        exit(1);
    }
    if (rl_options.paper_edge_weight_scale <= 0.0) {
        Log::fatal("--rl_paper_edge_weight_scale must be > 0.\n");
        exit(1);
    }

    WeightRules* weight_rules = new WeightRules();
    weight_rules->initialize_from_args(arguments);

    RNN_Genome* seed_genome =
        create_rl_seed_genome(rl_spec, rl_seed_hidden_nodes, weight_rules, rl_options, seed_node_type);
    seed_genome->set_random_seed(evolution_seed);
    apply_rl_paper_genome_settings(seed_genome, rl_options, false);
    seed_genome->initialize_randomly();
    apply_rl_paper_genome_settings(seed_genome, rl_options, true);
    Log::info(
        "Generated RL seed genome for %s with %d encoded inputs, %d outputs, and %d %s hidden nodes\n",
        rl_spec.name.c_str(), (int32_t) get_rl_encoded_observation_names(rl_spec, rl_options).size(),
        (int32_t) rl_spec.action_names.size(), rl_seed_hidden_nodes, NODE_TYPES[seed_node_type].c_str()
    );

    SpeciationStrategy* speciation_strategy = generate_speciation_strategy_from_arguments(arguments, seed_genome);

    GenomeProperty* genome_property = new GenomeProperty();
    genome_property->generate_genome_property_from_arguments(arguments);
    genome_property->set_parameter_names(
        get_rl_encoded_observation_names(rl_spec, rl_options), seed_genome->get_output_parameter_names()
    );

    int32_t island_size;
    int32_t number_islands;
    int32_t max_genomes = 0;
    int32_t max_wallclock_seconds = 0;
    string save_genome_option = "all_best_genomes";
    int32_t growth_phase_genomes = 0;
    int32_t reduction_phase_genomes = 0;
    int32_t genome_size_log = 0;
    int32_t is_harada_selection = 0;
    int32_t is_sweet = 0;
    double harada_selection_ratio = 0.0;
    bool generate_op_log = false;
    bool generate_visualization_json = false;

    get_argument(arguments, "--island_size", true, island_size);
    get_argument(arguments, "--number_islands", true, number_islands);
    get_argument(arguments, "--max_genomes", false, max_genomes);
    candidate_budget = max_genomes;
    get_argument(arguments, "--max_wallclock_seconds", false, max_wallclock_seconds);
    get_argument(arguments, "--save_genome_option", false, save_genome_option);
    get_argument(arguments, "--growth_phase_genomes", false, growth_phase_genomes);
    get_argument(arguments, "--reduction_phase_genomes", false, reduction_phase_genomes);
    get_argument(arguments, "--genome_size_log", false, genome_size_log);
    get_argument(arguments, "--is_harada_selection", false, is_harada_selection);
    get_argument(arguments, "--harada_selection_ratio", false, harada_selection_ratio);
    get_argument(arguments, "--is_sweet", false, is_sweet);
    get_argument(arguments, "--generate_op_log", false, generate_op_log);
    get_argument(arguments, "--generate_visualization_json", false, generate_visualization_json);

    examm = new EXAMM(
        island_size, number_islands, 0, max_wallclock_seconds, speciation_strategy, weight_rules,
        genome_property, output_directory, save_genome_option, generate_op_log, generate_visualization_json,
        growth_phase_genomes, reduction_phase_genomes, genome_size_log, is_harada_selection, harada_selection_ratio,
        is_sweet, possible_node_type_strings, evolution_seed
    );

    write_rl_log_header();

    vector<thread> threads;
    for (int32_t i = 0; i < number_threads; i++) {
        threads.push_back(thread(snn_rl_thread, i));
    }

    for (int32_t i = 0; i < number_threads; i++) {
        threads[i].join();
    }

    examm->save_final_population();

    if (rl_write_trace) {
        write_best_episode_trace(examm->get_best_genome());
    }
    if (rl_write_neuron_trace) {
        write_best_neuron_trace(examm->get_best_genome());
    }

    ofstream completed(output_directory + "/completed");
    completed.close();

    if (rl_log_file.is_open()) {
        rl_log_file.close();
    }

    Log::info("completed %s RL run!\n", rl_spec.name.c_str());
    Log::release_id("main");

    delete examm;

    return 0;
}
