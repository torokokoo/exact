#include "lif_paper_node.hxx"

#include <cmath>
#include <cstdlib>
#include <fstream>
using std::ostream;

#include <random>
using std::minstd_rand0;
using std::uniform_real_distribution;

#include <string>
using std::string;

#include <vector>
using std::vector;

#include "common/log.hxx"
#include "common/random.hxx"
#include "rnn_node_interface.hxx"

namespace {
constexpr double LIF_PAPER_TAU = 50.0;
constexpr double LIF_PAPER_TAU_I = 10.0;
constexpr double LIF_PAPER_V_INIT = 0.0;
constexpr double LIF_PAPER_REST_OFFSET = 65.0;
constexpr double LIF_PAPER_THRESHOLD = -40.0;
constexpr double LIF_PAPER_RESET = -65.0;
}  // namespace

LIF_Paper_Node::LIF_Paper_Node(int32_t _innovation_number, int32_t _layer_type, double _depth)
    : RNN_Node_Interface(_innovation_number, _layer_type, _depth) {
    node_type = LIF_PAPER_NODE;
}

LIF_Paper_Node::LIF_Paper_Node(int32_t _innovation_number, int32_t _layer_type, double _depth, string _parameter_name)
    : RNN_Node_Interface(_innovation_number, _layer_type, _depth, _parameter_name) {
    node_type = LIF_PAPER_NODE;
}

LIF_Paper_Node::~LIF_Paper_Node() {
}

void LIF_Paper_Node::initialize_lamarckian(
    minstd_rand0& generator, NormalDistribution& normal_distribution, double mu, double sigma
) {
}

void LIF_Paper_Node::initialize_xavier(
    minstd_rand0& generator, uniform_real_distribution<double>& rng_1_1, double range
) {
}

void LIF_Paper_Node::initialize_kaiming(
    minstd_rand0& generator, NormalDistribution& normal_distribution, double range
) {
}

void LIF_Paper_Node::initialize_uniform_random(minstd_rand0& generator, uniform_real_distribution<double>& rng) {
}

void LIF_Paper_Node::input_fired(int32_t time, double incoming_output) {
    inputs_fired[time]++;
    input_values[time] += incoming_output;

    if (inputs_fired[time] < total_inputs) {
        return;
    } else if (inputs_fired[time] > total_inputs) {
        Log::fatal(
            "ERROR: inputs_fired on LIF_Paper_Node %d at time %d is %d and total_inputs is %d\n", innovation_number,
            time, inputs_fired[time], total_inputs
        );
        exit(1);
    }

    double external_current = 0.0;
    double incoming_excitation = 0.0;
    double incoming_inhibition = 0.0;
    if (layer_type == INPUT_LAYER) {
        external_current = input_values[time];
    } else if (input_values[time] >= 0.0) {
        incoming_excitation = input_values[time];
    } else {
        incoming_inhibition = -input_values[time];
    }

    double prev_excitation = time > 0 ? excitatory_conductance[time - 1] : 0.0;
    double prev_inhibition = time > 0 ? inhibitory_conductance[time - 1] : 0.0;
    excitatory_conductance[time] = prev_excitation + (-prev_excitation / LIF_PAPER_TAU_I) + incoming_excitation;
    inhibitory_conductance[time] = prev_inhibition + (-prev_inhibition / LIF_PAPER_TAU_I) + incoming_inhibition;

    double v_prev = time > 0 ? membrane_potential[time - 1] : LIF_PAPER_V_INIT;
    double dv = (-v_prev + excitatory_conductance[time] - inhibitory_conductance[time] + external_current
                 - LIF_PAPER_REST_OFFSET)
                / LIF_PAPER_TAU;
    double v = v_prev + dv;

    pre_reset_potential[time] = v;
    if (v >= LIF_PAPER_THRESHOLD) {
        spike_output[time] = 1.0;
        membrane_potential[time] = LIF_PAPER_RESET;
    } else {
        spike_output[time] = 0.0;
        membrane_potential[time] = v;
    }
    output_values[time] = spike_output[time];
}

void LIF_Paper_Node::try_update_deltas(int32_t time) {
    if (outputs_fired[time] < total_outputs) {
        return;
    } else if (outputs_fired[time] > total_outputs) {
        Log::fatal(
            "ERROR: outputs_fired on LIF_Paper_Node %d at time %d is %d and total_outputs is %d\n", innovation_number,
            time, outputs_fired[time], total_outputs
        );
        exit(1);
    }
    d_input[time] = 0.0;
}

void LIF_Paper_Node::error_fired(int32_t time, double error) {
    outputs_fired[time]++;
    try_update_deltas(time);
}

void LIF_Paper_Node::output_fired(int32_t time, double delta) {
    outputs_fired[time]++;
    try_update_deltas(time);
}

int32_t LIF_Paper_Node::get_number_weights() const {
    return 0;
}

double LIF_Paper_Node::get_membrane_potential(int32_t time) const {
    return membrane_potential[time];
}

double LIF_Paper_Node::get_spike_output(int32_t time) const {
    return spike_output[time];
}

void LIF_Paper_Node::get_weights(vector<double>& parameters) const {
    parameters.clear();
}

void LIF_Paper_Node::set_weights(const vector<double>& parameters) {
}

void LIF_Paper_Node::get_weights(int32_t& offset, vector<double>& parameters) const {
}

void LIF_Paper_Node::set_weights(int32_t& offset, const vector<double>& parameters) {
}

void LIF_Paper_Node::get_gradients(vector<double>& gradients) {
    gradients.clear();
}

void LIF_Paper_Node::reset(int32_t _series_length) {
    series_length = _series_length;

    pre_reset_potential.assign(series_length, 0.0);
    membrane_potential.assign(series_length, LIF_PAPER_V_INIT);
    spike_output.assign(series_length, 0.0);
    excitatory_conductance.assign(series_length, 0.0);
    inhibitory_conductance.assign(series_length, 0.0);

    d_input.assign(series_length, 0.0);
    error_values.assign(series_length, 0.0);

    input_values.assign(series_length, 0.0);
    output_values.assign(series_length, 0.0);

    inputs_fired.assign(series_length, 0);
    outputs_fired.assign(series_length, 0);
}

void LIF_Paper_Node::copy_base_state(LIF_Paper_Node* n) const {
    n->pre_reset_potential = pre_reset_potential;
    n->membrane_potential = membrane_potential;
    n->spike_output = spike_output;
    n->excitatory_conductance = excitatory_conductance;
    n->inhibitory_conductance = inhibitory_conductance;

    n->series_length = series_length;
    n->input_values = input_values;
    n->output_values = output_values;
    n->error_values = error_values;
    n->d_input = d_input;

    n->inputs_fired = inputs_fired;
    n->total_inputs = total_inputs;
    n->outputs_fired = outputs_fired;
    n->total_outputs = total_outputs;
    n->enabled = enabled;
    n->forward_reachable = forward_reachable;
    n->backward_reachable = backward_reachable;
}

RNN_Node_Interface* LIF_Paper_Node::copy() const {
    LIF_Paper_Node* n = nullptr;
    if (layer_type == HIDDEN_LAYER) {
        n = new LIF_Paper_Node(innovation_number, layer_type, depth);
    } else {
        n = new LIF_Paper_Node(innovation_number, layer_type, depth, parameter_name);
    }
    copy_base_state(n);
    return n;
}

void LIF_Paper_Node::write_to_stream(ostream& out) {
    RNN_Node_Interface::write_to_stream(out);
}
