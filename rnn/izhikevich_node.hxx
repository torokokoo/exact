#ifndef EXAMM_IZHIKEVICH_NODE_HXX
#define EXAMM_IZHIKEVICH_NODE_HXX

#include <fstream>
using std::ostream;

#include <random>
using std::minstd_rand0;
using std::uniform_real_distribution;

#include <string>
using std::string;

#include <vector>
using std::vector;

#include "common/random.hxx"
#include "rnn_node_interface.hxx"

class Izhikevich_Node : public RNN_Node_Interface {
   private:
    vector<double> membrane_potential;
    vector<double> pre_reset_potential;
    vector<double> recovery_variable;
    vector<double> spike_output;
    vector<double> excitatory_conductance;
    vector<double> inhibitory_conductance;

    void copy_base_state(Izhikevich_Node* node) const;

   public:
    Izhikevich_Node(int32_t _innovation_number, int32_t _layer_type, double _depth);
    Izhikevich_Node(int32_t _innovation_number, int32_t _layer_type, double _depth, string _parameter_name);
    ~Izhikevich_Node();

    void initialize_lamarckian(
        minstd_rand0& generator, NormalDistribution& normal_distribution, double mu, double sigma
    );
    void initialize_xavier(minstd_rand0& generator, uniform_real_distribution<double>& rng1_1, double range);
    void initialize_kaiming(minstd_rand0& generator, NormalDistribution& normal_distribution, double range);
    void initialize_uniform_random(minstd_rand0& generator, uniform_real_distribution<double>& rng);

    void input_fired(int32_t time, double incoming_output);

    void try_update_deltas(int32_t time);
    void error_fired(int32_t time, double error);
    void output_fired(int32_t time, double delta);

    int32_t get_number_weights() const;

    double get_membrane_potential(int32_t time) const;
    double get_pre_reset_potential(int32_t time) const {
        return pre_reset_potential[time];
    }
    double get_recovery_variable(int32_t time) const;
    double get_spike_output(int32_t time) const;
    double get_excitatory_conductance(int32_t time) const { return excitatory_conductance[time]; }
    double get_inhibitory_conductance(int32_t time) const { return inhibitory_conductance[time]; }

    void get_weights(vector<double>& parameters) const;
    void set_weights(const vector<double>& parameters);

    void get_weights(int32_t& offset, vector<double>& parameters) const;
    void set_weights(int32_t& offset, const vector<double>& parameters);

    void get_gradients(vector<double>& gradients);

    void reset(int32_t _series_length);

    void write_to_stream(ostream& out);

    RNN_Node_Interface* copy() const;
};

#endif
