// Turns the float weights into the quantized model (offline), saves/loads it, builds the LUTs.
#include "qmodel.hpp"
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <sys/stat.h>

using namespace iops;

namespace {

QLinear quant_linear(const std::vector<float>& W, int rows, int cols) {
    QLinear L;
    L.rows = rows; L.cols = cols;
    L.w.resize((size_t)rows * cols);
    L.m.resize(rows);
    L.k.resize(rows);
    for (int r = 0; r < rows; r++) {
        const float* w = W.data() + (size_t)r * cols;
        double mx = 0;
        for (int i = 0; i < cols; i++) mx = std::max(mx, (double)std::fabs(w[i]));
        if (mx == 0) { L.m[r] = 0; L.k[r] = 0; std::fill_n(L.w.begin() + (size_t)r * cols, cols, 0); continue; }
        for (int i = 0; i < cols; i++) L.w[(size_t)r * cols + i] = (int8_t)clampq(std::llround(w[i] * 127.0 / mx), 127);
        // row scale mx/127 = f * 2^x with f in [0.5, 1)  ->  m = round(f * 2^15), k = 15 - x
        int x;
        double f = std::frexp(mx / 127.0, &x);
        long long m = std::llround(f * 32768.0);
        if (m == 32768) { m = 16384; x += 1; }
        if (15 - x > 127 || 15 - x < -128) throw std::runtime_error("weight scale out of range");
        L.m[r] = (uint32_t)m;
        L.k[r] = (int8_t)(15 - x);
    }
    return L;
}

QNorm quant_norm(const std::vector<float>& g) {
    QNorm n;
    double mx = 0;
    for (float v : g) mx = std::max(mx, (double)std::fabs(v));
    n.g.resize(g.size());
    for (size_t i = 0; i < g.size(); i++) n.g[i] = (int16_t)std::llround(g[i] * 32767.0 / mx);
    int x;
    double f = std::frexp(mx / 32767.0, &x);
    long long m = std::llround(f * 65536.0);
    if (m == 65536) { m = 32768; x += 1; }
    n.s.m = (uint32_t)m;
    n.s.e = x - 16;
    return n;
}

// ---- binary file helpers ----
template <class T> void wr(std::ofstream& f, const T& v) { f.write((const char*)&v, sizeof(T)); }
template <class T> void wrv(std::ofstream& f, const std::vector<T>& v) {
    uint64_t n = v.size(); wr(f, n); f.write((const char*)v.data(), (std::streamsize)(n * sizeof(T)));
}
template <class T> void rd(std::ifstream& f, T& v) { f.read((char*)&v, sizeof(T)); }
template <class T> void rdv(std::ifstream& f, std::vector<T>& v) {
    uint64_t n; rd(f, n); v.resize(n); f.read((char*)v.data(), (std::streamsize)(n * sizeof(T)));
}
void wr_lin(std::ofstream& f, const QLinear& L) { wr(f, L.rows); wr(f, L.cols); wrv(f, L.w); wrv(f, L.m); wrv(f, L.k); }
void rd_lin(std::ifstream& f, QLinear& L) { rd(f, L.rows); rd(f, L.cols); rdv(f, L.w); rdv(f, L.m); rdv(f, L.k); }
void wr_norm(std::ofstream& f, const QNorm& n) { wrv(f, n.g); wr(f, n.s.m); wr(f, n.s.e); }
void rd_norm(std::ifstream& f, QNorm& n) { rdv(f, n.g); rd(f, n.s.m); rd(f, n.s.e); }

const char MAGIC[8] = {'G', 'O', 'L', 'D', 'Q', '0', '0', '2'};

}  // namespace

const char* const SITE_NAMES[NSITE] = {"ln1", "att", "ln2", "h", "head"};

QModel QModel::quantize(const Config& c, const FloatWeights& w, double max_abs_residual, const std::string& a16) {
    QModel q;
    q.c = c;
    // Sites listed in a16 (comma separated, or "all") use int16 activations.
    for (int i = 0; i < NSITE; i++) {
        std::string list = "," + a16 + ",";
        if (a16 == "all" || list.find("," + std::string(SITE_NAMES[i]) + ",") != std::string::npos) q.qmax[i] = 32767;
    }
    // Residual fractional bits: keep 4x headroom below 2^31 over the calibrated maximum.
    int need = (int)std::ceil(std::log2(std::max(max_abs_residual, 1.0)));
    q.FR = std::min(20, 31 - 2 - need);
    q.epsq = std::llround(c.eps * c.dim * std::ldexp(1.0, 2 * q.FR));
    q.sqrt_dim = (int)std::lround(std::sqrt((double)c.dim));
    if (q.sqrt_dim * q.sqrt_dim != c.dim) throw std::runtime_error("dim is not a perfect square");
    q.embed = quant_linear(w.embed, c.vocab, c.dim);
    q.norm = quant_norm(w.norm);
    for (auto& L : w.layers) {
        QLayer Q;
        Q.ln1 = quant_norm(L.ln1);
        Q.ln2 = quant_norm(L.ln2);
        Q.wq = quant_linear(L.wq, c.dim, c.dim);
        Q.wk = quant_linear(L.wk, c.kv_dim, c.dim);
        Q.wv = quant_linear(L.wv, c.kv_dim, c.dim);
        Q.wo = quant_linear(L.wo, c.dim, c.dim);
        Q.wg = quant_linear(L.wg, c.hidden, c.dim);
        Q.wu = quant_linear(L.wu, c.hidden, c.dim);
        Q.wd = quant_linear(L.wd, c.dim, c.hidden);
        q.layers.push_back(std::move(Q));
    }
    q.build_luts();
    return q;
}

void QModel::build_luts() {
    isqrt.resize(ISQRT_N);
    for (int i = 0; i < ISQRT_N; i++)
        isqrt[i] = (uint32_t)std::llround(std::ldexp(1.0, 30) / std::sqrt((i + ISQRT_LO + 0.5) * 4096.0));
    exp2.resize(EXP2_N);
    for (int f = 0; f < EXP2_N; f++) exp2[f] = (uint32_t)std::llround(std::ldexp(1.0, EXP2_Q) * std::exp2(-f / 256.0));
    sig.resize(SIG_N);
    for (int i = 0; i < SIG_N; i++) {
        double x = (i - SIG_OFF + 0.5) / 64.0;
        sig[i] = (uint16_t)std::llround(32768.0 / (1.0 + std::exp(-x)));
    }
    int half = c.head_dim / 2;
    rope_cos.resize((size_t)c.max_ctx * half);
    rope_sin.resize(rope_cos.size());
    std::vector<float> cv(half), sv(half);
    for (int p = 0; p < c.max_ctx; p++) {
        rope_tables_f(c, p, cv.data(), sv.data());
        for (int i = 0; i < half; i++) {
            rope_cos[(size_t)p * half + i] = (int16_t)std::lround(cv[i] * (1 << ROPE_Q));
            rope_sin[(size_t)p * half + i] = (int16_t)std::lround(sv[i] * (1 << ROPE_Q));
        }
    }
    std::memcpy(luts.isqrt, isqrt.data(), sizeof(luts.isqrt));
    std::memcpy(luts.exp2, exp2.data(), sizeof(luts.exp2));
    std::memcpy(luts.sig, sig.data(), sizeof(luts.sig));
    luts.max_ctx = c.max_ctx;
    luts.half = half;
    luts.rope_cos = rope_cos.data();
    luts.rope_sin = rope_sin.data();
}

void QModel::save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(MAGIC, 8);
    wr(f, FR); wr(f, epsq); wr(f, sqrt_dim);
    for (int i = 0; i < NSITE; i++) wr(f, qmax[i]);
    wr_lin(f, embed);
    wr_norm(f, norm);
    uint32_t n = (uint32_t)layers.size(); wr(f, n);
    for (auto& L : layers) {
        wr_norm(f, L.ln1); wr_norm(f, L.ln2);
        for (const QLinear* p : {&L.wq, &L.wk, &L.wv, &L.wo, &L.wg, &L.wu, &L.wd}) wr_lin(f, *p);
    }
}

QModel QModel::load(const std::string& path, const Config& c) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path + " (run: gold quant)");
    char magic[8];
    f.read(magic, 8);
    if (std::memcmp(magic, MAGIC, 8) != 0) throw std::runtime_error("not a quantized model: " + path);
    QModel q;
    q.c = c;
    rd(f, q.FR); rd(f, q.epsq); rd(f, q.sqrt_dim);
    for (int i = 0; i < NSITE; i++) rd(f, q.qmax[i]);
    rd_lin(f, q.embed);
    rd_norm(f, q.norm);
    uint32_t n; rd(f, n);
    if ((int)n != c.n_layers) throw std::runtime_error("layer count mismatch");
    q.layers.resize(n);
    for (auto& L : q.layers) {
        rd_norm(f, L.ln1); rd_norm(f, L.ln2);
        for (QLinear* p : {&L.wq, &L.wk, &L.wv, &L.wo, &L.wg, &L.wu, &L.wd}) rd_lin(f, *p);
    }
    if (!f) throw std::runtime_error("short read in " + path);
    q.build_luts();
    return q;
}

void QModel::write_luts_hex(const std::string& dir) const {
    mkdir(dir.c_str(), 0755);
    auto dump = [&](const std::string& name, auto& v, int digits) {
        std::ofstream f(dir + "/" + name);
        char buf[32];
        for (auto x : v) {
            std::snprintf(buf, sizeof buf, "%0*llx\n", digits, (unsigned long long)x & ((1ull << (4 * digits)) - 1));
            f << buf;
        }
    };
    dump("isqrt.hex", isqrt, 6);
    dump("exp2.hex", exp2, 6);
    dump("sigmoid.hex", sig, 4);
    dump("rope_cos.hex", rope_cos, 4);
    dump("rope_sin.hex", rope_sin, 4);
}

Trace::Trace(const std::string& path) {
    f_ = std::fopen(path.c_str(), "wb");
    if (!f_) throw std::runtime_error("cannot write " + path);
    std::fwrite("GOLDTR01", 1, 8, f_);
}
Trace::~Trace() { if (f_) std::fclose(f_); }

// Record: u16 name length, name, u8 element width (1/2/4/8, signed), u32 count, data.
void Trace::rec(const std::string& name, int width, const void* data, int n) {
    uint16_t l = (uint16_t)name.size();
    uint8_t w = (uint8_t)width;
    uint32_t cnt = (uint32_t)n;
    std::fwrite(&l, 2, 1, f_);
    std::fwrite(name.data(), 1, l, f_);
    std::fwrite(&w, 1, 1, f_);
    std::fwrite(&cnt, 4, 1, f_);
    std::fwrite(data, (size_t)width, (size_t)n, f_);
}
