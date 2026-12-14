// The quantized SmolLM2 (int8 weights) and its integer-only forward pass: the golden model.
#pragma once
#include <cstdio>
#include <string>
#include <vector>
#include "intops.hpp"
#include "model.hpp"
#include "pool.hpp"

// One linear layer: int8 weights, one scale per output row (real W = W_q * m * 2^-k).
struct QLinear {
    int rows = 0, cols = 0;
    std::vector<int8_t> w;       // [rows x cols]
    std::vector<uint32_t> m;     // [rows], in [2^14, 2^15) (0 for an all-zero row)
    std::vector<int8_t> k;       // [rows]
};

// RMSNorm gains: int16 with one scale (real g = g_q * s.m * 2^s.e).
struct QNorm {
    std::vector<int16_t> g;
    iops::QScale s;
};

struct QLayer {
    QNorm ln1, ln2;
    QLinear wq, wk, wv, wo, wg, wu, wd;
};

// Activation quantization sites and their width (QMAX 127 = int8, 32767 = int16).
enum Site { SITE_LN1, SITE_ATT, SITE_LN2, SITE_H, SITE_HEAD, NSITE };
extern const char* const SITE_NAMES[NSITE];   // "ln1", "att", "ln2", "h", "head"

struct QModel {
    Config c;
    int32_t qmax[NSITE] = {127, 127, 127, 127, 127};
    int FR = 0;               // fractional bits of the residual stream
    int64_t epsq = 0;         // round(eps * dim * 2^(2 FR))
    int sqrt_dim = 0;         // sqrt(dim), must be an integer
    QLinear embed;            // [vocab x dim], also the LM head
    std::vector<QLayer> layers;
    QNorm norm;

    // Lookup tables (generated, never loaded from elsewhere: they are part of the spec).
    std::vector<uint32_t> isqrt, exp2;
    std::vector<uint16_t> sig;
    std::vector<int16_t> rope_cos, rope_sin;
    iops::Luts luts;

    static QModel quantize(const Config& c, const FloatWeights& w, double max_abs_residual, const std::string& a16);
    void save(const std::string& path) const;
    static QModel load(const std::string& path, const Config& c);
    void build_luts();
    void write_luts_hex(const std::string& dir) const;
};

// Named trace of every intermediate value, for the RTL testbench.
class Trace {
public:
    explicit Trace(const std::string& path);
    ~Trace();
    void put(const std::string& name, const int8_t* v, int n) { rec(name, 1, v, n); }
    void put(const std::string& name, const int16_t* v, int n) { rec(name, 2, v, n); }
    void put(const std::string& name, const int32_t* v, int n) { rec(name, 4, v, n); }
    void put(const std::string& name, const int64_t* v, int n) { rec(name, 8, v, n); }
    void put(const std::string& name, iops::QScale s) { int64_t v[2] = {s.m, s.e}; rec(name, 8, v, 2); }

private:
    FILE* f_ = nullptr;
    void rec(const std::string& name, int width, const void* data, int n);
};

class IntModel {
public:
    IntModel(const QModel& q, Pool& pool);
    void reset();
    // One token at position pos; logits are FL fixed point (real = logit / 2^16).
    void forward(int token, int pos, int64_t* logits, HiddenSink* hidden = nullptr, Trace* trace = nullptr);
    long long saturations = 0;   // residual clamps (should stay 0)

private:
    const QModel& q_;
    Pool& pool_;
    std::vector<int32_t> r_;
    std::vector<int16_t> xq_, hq_, attq_;
    std::vector<int8_t> kcache_, vcache_, qq_;
    std::vector<iops::QScale> kscale_, vscale_, qscale_;
    std::vector<int64_t> z_, qv_, kv_, vv_, att_, gate_, up_, h_, delta_;
    std::vector<int64_t> scores_, acc_;
    std::vector<uint32_t> ebuf_;
    void linear(const QLinear& L, const int16_t* x, iops::QScale xs, int frac_out, int64_t* out);
};
