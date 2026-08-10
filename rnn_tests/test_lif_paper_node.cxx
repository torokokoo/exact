#include <cmath>
using std::fabs;

#include <cstdio>
using std::remove;

#include <cstdlib>
using std::exit;

#include <iostream>
using std::cerr;
using std::cout;

#include <string>
using std::string;

#include <vector>
using std::vector;

#include "rnn/generate_nn.hxx"
#include "rnn/lif_paper_node.hxx"
#include "rnn/rnn_genome.hxx"
#include "rnn/rnn_node_interface.hxx"
#include "weights/weight_rules.hxx"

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
    if (fabs(actual - expected) > tolerance) {
        cerr << "FAILED: " << message << " actual=" << actual << " expected=" << expected << "\n";
        exit(1);
    }
}

void test_registration_and_factory() {
    string node_type = "lif_paper";
    require(node_type_from_string(node_type) == LIF_PAPER_NODE, "node_type_from_string resolves lif_paper");
    require(NODE_TYPES[LIF_PAPER_NODE] == "lif_paper", "NODE_TYPES labels LIF_PAPER_NODE");

    int32_t innovation = 4;
    RNN_Node_Interface* node = create_hidden_node(LIF_PAPER_NODE, innovation, 0.5);
    require(node != nullptr, "create_hidden_node returns a LIF paper node");
    require(innovation == 5, "create_hidden_node increments innovation counter");
    require(node->get_node_type() == LIF_PAPER_NODE, "created node has LIF paper type");
    require(node->get_number_weights() == 0, "LIF paper node has fixed parameters");
    delete node;
}

void test_forward_dynamics() {
    LIF_Paper_Node node(1, HIDDEN_LAYER, 0.5);
    node.reset(5);
    node.total_inputs = 1;
    node.total_outputs = 1;

    node.input_fired(0, 0.0);
    node.input_fired(1, 150.0);
    node.input_fired(2, 150.0);
    node.input_fired(3, 150.0);
    node.input_fired(4, 150.0);

    require_close(node.get_spike_output(0), 1.0, "LIF paper spikes from paper v_init and threshold");
    require_close(node.get_membrane_potential(0), -65.0, "LIF paper first spike resets membrane");
    require_close(node.get_spike_output(1), 0.0, "LIF paper reset suppresses the next step");
    require_close(node.get_spike_output(4), 1.0, "LIF paper sustained high conductance spikes");
    require_close(node.get_membrane_potential(4), -65.0, "LIF paper high-conductance spike resets membrane");
}

void test_copy_and_reset() {
    LIF_Paper_Node node(1, HIDDEN_LAYER, 0.5);
    node.reset(1);
    node.total_inputs = 1;
    node.total_outputs = 1;
    node.input_fired(0, 150.0);

    RNN_Node_Interface* copy = node.copy();
    require(copy->get_node_type() == LIF_PAPER_NODE, "copy preserves node type");
    delete copy;

    node.reset(2);
    require(node.output_values.size() == 2, "reset resizes output values");
    require_close(node.output_values[0], 0.0, "reset clears output");
}

void test_genome_serialization_roundtrip() {
    WeightRules weight_rules;
    vector<string> input_names{"x"};
    vector<string> output_names{"y"};
    RNN_Genome* genome = create_lif_paper(input_names, 1, 1, output_names, 1, &weight_rules);
    genome->initialize_randomly();

    require(genome->get_node_count(LIF_PAPER_NODE) == 1, "create_lif_paper creates one hidden node");

    vector<double> before;
    genome->get_weights(before);

    const string path = "/private/tmp/exact_lif_paper_roundtrip.bin";
    genome->write_to_file(path);

    RNN_Genome loaded(path);
    vector<double> after = loaded.get_best_parameters();

    require(loaded.get_node_count(LIF_PAPER_NODE) == 1, "roundtrip preserves LIF paper node type");
    require(before.size() == after.size(), "roundtrip preserves parameter vector size");
    for (int32_t i = 0; i < (int32_t) before.size(); i++) {
        require_close(after[i], before[i], "roundtrip preserves parameters");
    }

    remove(path.c_str());
    delete genome;
}

int main() {
    test_registration_and_factory();
    test_forward_dynamics();
    test_copy_and_reset();
    test_genome_serialization_roundtrip();
    cout << "ALL LIF PAPER NODE TESTS PASSED\n";
    return 0;
}
