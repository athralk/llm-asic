// SmolLM2 (Llama architecture) in fp32: the float reference inside the golden-model tool.
#pragma once
#include <string>
#include <vector>
#include "pool.hpp"

struct Config {
    int dim = 0, hidden = 0, n_layers = 0, n_heads = 0, n_kv = 0, head_dim = 0, vocab = 0;
    int kv_dim = 0;
    double eps = 1e-5, theta = 10000.0;
    int max_ctx = 512;
    static Config load(const std::string& config_json_path);
};

struct FloatLayer {
    std::vector<float> ln1, ln2;               // [dim]
    std::vector<float> wq, wk, wv, wo;          // [rows x cols], row-major
    std::vector<float> wg, wu, wd;
};

struct FloatWeights {
    std::vector<float> embed;                   // [vocab x dim], also the LM head
    std::vector<FloatLayer> layers;
    std::vector<float> norm;                    // [dim]
    static FloatWeights load(const std::string& safetensors_path, const Config& c);
};

// Optional per-token observer: residual stream after the embedding, after every layer,
// and after the final norm (n_layers + 2 vectors of length dim).
using HiddenSink = std::vector<std::vector<float>>;

class FloatModel {
public:
    FloatModel(const Config& c, const FloatWeights& w, Pool& pool);
    void reset();                                       // clear the KV cache
    // Runs one token at position pos and fills logits[vocab].
    void forward(int token, int pos, float* logits, HiddenSink* hidden = nullptr);
    // Largest |residual| seen since construction (used to calibrate the integer model).
    double max_abs_residual = 0;

private:
    const Config& c_;
    const FloatWeights& w_;
    Pool& pool_;
    std::vector<float> kcache_, vcache_;               // [layer][pos][kv_dim]
    std::vector<float> x_, xb_, q_, k_, v_, att_, xb2_, hb_, hb2_, scores_;
    void matvec(float* out, const float* W, const float* x, int rows, int cols);
};

void rope_tables_f(const Config& c, int pos, float* cosv, float* sinv);  // [head_dim/2]
