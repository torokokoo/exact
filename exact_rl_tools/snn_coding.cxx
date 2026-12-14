#include "snn_coding.hxx"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "rnn/rnn_node_interface.hxx"

RLInputEncoding parse_rl_input_encoding(const std::string& name) {
    std::string s = name;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    if (s == "paper_small_signed") {
        return RLInputEncoding::PAPER_SMALL_SIGNED;
    }
    for (int i = 0; i <= static_cast<int>(RLInputEncoding::CRAMER_INVERSE_LATENCY); ++i) {
        auto e = static_cast<RLInputEncoding>(i);
        if (s == rl_input_encoding_name(e)) {
            return e;
        }
    }
    throw std::invalid_argument("Unknown RL input encoding: " + name);
}
std::string rl_input_encoding_name(RLInputEncoding e) {
    static const char* names[] = {
        "direct",
        "loyola_signed_current",
        "loyola_interval_single_spike",
        "loyola_temporal_latency",
        "schuman_binning_spike_train",
        "loyola_large_single_spike",
        "loyola_large_multi_spike",
        "esser_stochastic_rate",
        "cramer_inverse_latency"
    };
    return names[static_cast<int>(e)];
}
void generate_snn_large_intervals(
    SNNCodingOptions& o, const std::vector<double>& means, const std::vector<double>& stddevs,
    const std::vector<double>& widths, int seed
) {
    if (means.empty() || means.size() != stddevs.size() || means.size() != widths.size() || !o.large_centers.empty()
        || !o.large_half_widths.empty()) {
        throw std::invalid_argument("Choose explicit intervals OR Gaussian parameters for each feature");
    }
    for (size_t m = 0; m < means.size(); ++m) {
        if (!std::isfinite(means[m]) || !std::isfinite(stddevs[m]) || stddevs[m] <= 0 || !std::isfinite(widths[m])
            || widths[m] <= 0) {
            throw std::invalid_argument("Invalid Gaussian interval parameters");
        }
    }
    std::minstd_rand0 rng(seed);
    for (size_t m = 0; m < means.size(); ++m) {
        std::normal_distribution<double> normal(means[m], stddevs[m]);
        for (int k = 0; k < 20; ++k) {
            o.large_centers.push_back(normal(rng));
            o.large_half_widths.push_back(widths[m]);
        }
    }
}
bool is_spike_decoder(RLActionDecoder d) {
    return d == RLActionDecoder::PAPER_SPIKE_COUNT || d == RLActionDecoder::LOYOLA_FIRST_SPIKE
           || d == RLActionDecoder::CRAMER_MAX_MEMBRANE_POTENTIAL;
}
int snn_channels_per_feature(RLInputEncoding e, const SNNCodingOptions& o) {
    if (e == RLInputEncoding::PAPER_SMALL_SIGNED) {
        return 2;
    }
    if (e == RLInputEncoding::LOYOLA_LARGE_SINGLE_SPIKE || e == RLInputEncoding::LOYOLA_LARGE_MULTI_SPIKE) {
        return 20;
    }
    if (e == RLInputEncoding::LOYOLA_INTERVAL_SINGLE_SPIKE || e == RLInputEncoding::SCHUMAN_BINNING_SPIKE_TRAIN) {
        return o.bins;
    }
    return 1;
}
void validate_snn_coding(RLInputEncoding e, const SNNCodingOptions& o, int features, int steps) {
    if (steps <= 0 || o.bins <= 0 || o.max_spikes <= 0 || o.outputs_per_action <= 0) {
        throw std::invalid_argument("SNN steps, bins, max spikes and outputs per action must be positive");
    }
    if (e == RLInputEncoding::SCHUMAN_BINNING_SPIKE_TRAIN && o.max_spikes > steps) {
        throw std::invalid_argument("SNN max spikes exceeds simulation window");
    }
    if (!std::isfinite(o.large_current) || o.large_current < 0 || !std::isfinite(o.input_tau) || o.input_tau <= 0
        || !std::isfinite(o.input_threshold) || o.input_threshold <= 0 || o.input_threshold >= 1) {
        throw std::invalid_argument("Invalid SNN current, tau or threshold");
    }
    if (e == RLInputEncoding::DIRECT || e == RLInputEncoding::PAPER_SMALL_SIGNED) {
        return;
    }
    if (o.observation_min.size() != static_cast<size_t>(features)
        || o.observation_max.size() != static_cast<size_t>(features)) {
        throw std::invalid_argument("Provide --rl_observation_min and --rl_observation_max for every feature");
    }
    for (int i = 0; i < features; ++i) {
        if (!std::isfinite(o.observation_min[i]) || !std::isfinite(o.observation_max[i])
            || o.observation_min[i] >= o.observation_max[i]
            || !std::isfinite(o.observation_max[i] - o.observation_min[i])) {
            throw std::invalid_argument("Invalid observation normalization bounds");
        }
    }
    if (e == RLInputEncoding::LOYOLA_LARGE_SINGLE_SPIKE || e == RLInputEncoding::LOYOLA_LARGE_MULTI_SPIKE) {
        if (o.large_centers.size() != static_cast<size_t>(features * 20)
            || o.large_half_widths.size() != o.large_centers.size()) {
            throw std::invalid_argument("Large encoding requires 20 explicit centers and half-widths per feature");
        }
        for (size_t i = 0; i < o.large_centers.size(); ++i) {
            if (!std::isfinite(o.large_centers[i]) || !std::isfinite(o.large_half_widths[i])
                || o.large_half_widths[i] <= 0) {
                throw std::invalid_argument("Invalid large encoding intervals");
            }
        }
    }
}
SNNMatrix encode_snn_input(
    const std::vector<double>& x, RLInputEncoding e, const SNNCodingOptions& o, int steps, int node_type,
    std::minstd_rand0& rng
) {
    if (steps <= 0 || o.bins <= 0 || o.max_spikes <= 0) {
        throw std::invalid_argument("Invalid encoding dimensions");
    }
    int channels = snn_channels_per_feature(e, o);
    SNNMatrix result(x.size() * channels, std::vector<double>(steps, 0.0));
    for (size_t m = 0; m < x.size(); ++m) {
        double v = x[m];
        if (!std::isfinite(v)) {
            throw std::invalid_argument("Nonfinite encoder input");
        }
        if (e == RLInputEncoding::DIRECT) {
            std::fill(result[m].begin(), result[m].end(), v);
            continue;
        }
        if (e == RLInputEncoding::PAPER_SMALL_SIGNED) {
            throw std::invalid_argument("Signed current is encoded by RL adapter");
        }
        if (v < 0 || v > 1) {
            throw std::invalid_argument("SNN encoder requires normalized inputs");
        }
        if (e == RLInputEncoding::LOYOLA_LARGE_SINGLE_SPIKE || e == RLInputEncoding::LOYOLA_LARGE_MULTI_SPIKE) {
            for (int k = 0; k < 20; ++k) {
                size_t c = m * 20 + k;
                if (c >= o.large_centers.size() || c >= o.large_half_widths.size()) {
                    throw std::invalid_argument("Missing large intervals");
                }
                if (std::abs(v - o.large_centers[c]) <= o.large_half_widths[c]) {
                    if (e == RLInputEncoding::LOYOLA_LARGE_SINGLE_SPIKE) {
                        result[c][0] = 1;
                    } else {
                        double current =
                            o.large_current > 0 ? o.large_current : (node_type == IZHIKEVICH_NODE ? 20 : 75);
                        std::fill(result[c].begin(), result[c].end(), current);
                    }
                }
            }
        } else if (
            e == RLInputEncoding::LOYOLA_INTERVAL_SINGLE_SPIKE || e == RLInputEncoding::SCHUMAN_BINNING_SPIKE_TRAIN
        ) {
            int bin = std::min(static_cast<int>(v * o.bins), o.bins - 1);
            double residual = v * o.bins - bin;
            int pulses = e == RLInputEncoding::LOYOLA_INTERVAL_SINGLE_SPIKE
                             ? 1
                             : std::min(static_cast<int>(residual * o.max_spikes) + 1, o.max_spikes);
            if (pulses > steps) {
                throw std::invalid_argument("Spike train exceeds window");
            }
            for (int t = 0; t < pulses; ++t) {
                result[m * channels + bin][t] = 1;
            }
        } else if (e == RLInputEncoding::ESSER_STOCHASTIC_RATE) {
            std::uniform_real_distribution<double> uniform(0, 1);
            for (double& s : result[m]) {
                s = uniform(rng) < v ? 1 : 0;
            }
        } else {
            double time = v * (steps - 1);
            if (e == RLInputEncoding::CRAMER_INVERSE_LATENCY) {
                if (v <= o.input_threshold) {
                    continue;
                }
                time = o.input_tau * std::log(v / (v - o.input_threshold));
                if (time > steps - 1) {
                    continue;
                }
            }
            int tick = std::clamp(static_cast<int>(std::ceil(time)), 0, steps - 1);
            result[m][tick] = 1;
        }
    }
    return result;
}
std::vector<double> snn_action_scores(const SNNMatrix& out, RLActionDecoder decoder, int group) {
    if (out.empty() || group <= 0 || out.size() % group || out[0].empty()) {
        throw std::invalid_argument("Invalid decoder dimensions");
    }
    size_t steps = out[0].size();
    bool peak = decoder == RLActionDecoder::CRAMER_MAX_MEMBRANE_POTENTIAL;
    bool first = decoder == RLActionDecoder::LOYOLA_FIRST_SPIKE;
    std::vector<double> scores(out.size() / group, (peak || first) ? -std::numeric_limits<double>::max() : 0);
    for (size_t n = 0; n < out.size(); ++n) {
        if (out[n].size() != steps) {
            throw std::invalid_argument("Ragged decoder matrix");
        }
        for (size_t t = 0; t < steps; ++t) {
            double v = out[n][t];
            if (!std::isfinite(v)) {
                throw std::invalid_argument("Nonfinite decoder output");
            }
            if (peak) {
                scores[n / group] = std::max(scores[n / group], v);
            } else if (first) {
                if (v > 0) {
                    scores[n / group] = std::max(scores[n / group], -static_cast<double>(t));
                }
            } else {
                scores[n / group] += v;
            }
        }
    }
    return scores;
}
int select_snn_action(const std::vector<double>& scores, std::minstd_rand0& rng) {
    if (scores.empty()) {
        throw std::invalid_argument("No actions to decode");
    }
    double best = *std::max_element(scores.begin(), scores.end());
    std::vector<int> ties;
    for (size_t i = 0; i < scores.size(); ++i) {
        if (scores[i] == best) {
            ties.push_back(i);
        }
    }
    if (ties.empty()) {
        throw std::invalid_argument("Invalid action scores");
    }
    if (ties.size() == 1) {
        return ties[0];
    }
    std::uniform_int_distribution<int> pick(0, ties.size() - 1);
    return ties[pick(rng)];
}
