#ifndef EXACT_SNN_CODING_HXX
#define EXACT_SNN_CODING_HXX
#include <random>
#include <string>
#include <vector>

#include "rl_environment.hxx"

enum class RLInputEncoding {
    DIRECT,
    PAPER_SMALL_SIGNED,
    LOYOLA_INTERVAL_SINGLE_SPIKE,
    LOYOLA_TEMPORAL_LATENCY,
    SCHUMAN_BINNING_SPIKE_TRAIN,
    LOYOLA_LARGE_SINGLE_SPIKE,
    LOYOLA_LARGE_MULTI_SPIKE,
    ESSER_STOCHASTIC_RATE,
    CRAMER_INVERSE_LATENCY
};

struct SNNCodingOptions {
    int bins = 5;
    int max_spikes = 5;
    int outputs_per_action = 1;
    double input_threshold = 0.2;
    double input_tau = 5.0;
    double large_current = 0.0;  // 0 selects 75 for LIF paper, 20 for Izhikevich.
    std::vector<double> observation_min, observation_max;
    // Explicit normalized Gaussian interval centers/half-widths (20 per feature).
    std::vector<double> large_centers, large_half_widths;
};
using SNNMatrix = std::vector<std::vector<double>>;  // channel-major, discrete 1 ms steps
RLInputEncoding parse_rl_input_encoding(const std::string& name);
std::string rl_input_encoding_name(RLInputEncoding encoding);
void generate_snn_large_intervals(
    SNNCodingOptions& options, const std::vector<double>& means, const std::vector<double>& stddevs,
    const std::vector<double>& half_widths, int seed
);
bool is_spike_decoder(RLActionDecoder decoder);
int snn_channels_per_feature(RLInputEncoding encoding, const SNNCodingOptions& options);
void validate_snn_coding(RLInputEncoding encoding, const SNNCodingOptions& options, int features, int steps);
SNNMatrix encode_snn_input(
    const std::vector<double>& normalized, RLInputEncoding encoding, const SNNCodingOptions& options, int steps,
    int node_type, std::minstd_rand0& rng
);
std::vector<double> snn_action_scores(const SNNMatrix& outputs, RLActionDecoder decoder, int outputs_per_action);
int select_snn_action(const std::vector<double>& scores, std::minstd_rand0& rng);
#endif
