#include "model.hpp"
#include "json.hpp"
#include "safetensors.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

Config Config::load(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    json::Value j = json::parse(ss.str());
    Config c;
    c.dim = (int)j["hidden_size"].as_int();
    c.hidden = (int)j["intermediate_size"].as_int();
    c.n_layers = (int)j["num_hidden_layers"].as_int();
    c.n_heads = (int)j["num_attention_heads"].as_int();
    c.n_kv = (int)j["num_key_value_heads"].as_int();
    c.vocab = (int)j["vocab_size"].as_int();
    c.eps = j["rms_norm_eps"].as_num();
    c.theta = j["rope_theta"].as_num();
    c.head_dim = c.dim / c.n_heads;
    c.kv_dim = c.n_kv * c.head_dim;
    if (!j["tie_word_embeddings"].b) throw std::runtime_error("expected tied embeddings");
    if (j.has("rope_interleaved") && j["rope_interleaved"].b) throw std::runtime_error("interleaved RoPE not supported");
    return c;
}

FloatWeights FloatWeights::load(const std::string& path, const Config& c) {
    SafeTensors st(path);
    FloatWeights w;
    long long D = c.dim, H = c.hidden, KV = c.kv_dim, V = c.vocab;
    w.embed = st.load_f32("model.embed_tokens.weight", {V, D});
    w.norm = st.load_f32("model.norm.weight", {D});
    for (int l = 0; l < c.n_layers; l++) {
        std::string p = "model.layers." + std::to_string(l) + ".";
        FloatLayer L;
        L.ln1 = st.load_f32(p + "input_layernorm.weight", {D});
        L.ln2 = st.load_f32(p + "post_attention_layernorm.weight", {D});
        L.wq = st.load_f32(p + "self_attn.q_proj.weight", {D, D});
        L.wk = st.load_f32(p + "self_attn.k_proj.weight", {KV, D});
        L.wv = st.load_f32(p + "self_attn.v_proj.weight", {KV, D});
        L.wo = st.load_f32(p + "self_attn.o_proj.weight", {D, D});
        L.wg = st.load_f32(p + "mlp.gate_proj.weight", {H, D});
        L.wu = st.load_f32(p + "mlp.up_proj.weight", {H, D});
        L.wd = st.load_f32(p + "mlp.down_proj.weight", {D, H});
        w.layers.push_back(std::move(L));
    }
    return w;
}

// Same arithmetic as HF: inv_freq = 1 / theta^(2i/d) in fp32, angle = pos * inv_freq in fp32.
void rope_tables_f(const Config& c, int pos, float* cosv, float* sinv) {
    int half = c.head_dim / 2;
    for (int i = 0; i < half; i++) {
        float inv = (float)(1.0 / std::pow(c.theta, (double)(2 * i) / c.head_dim));
        float a = (float)pos * inv;
        cosv[i] = std::cos(a);
        sinv[i] = std::sin(a);
    }
}

FloatModel::FloatModel(const Config& c, const FloatWeights& w, Pool& pool) : c_(c), w_(w), pool_(pool) {
    kcache_.assign((size_t)c.n_layers * c.max_ctx * c.kv_dim, 0.f);
    vcache_.assign(kcache_.size(), 0.f);
    x_.resize(c.dim); xb_.resize(c.dim); xb2_.resize(c.dim); q_.resize(c.dim); att_.resize(c.dim);
    k_.resize(c.kv_dim); v_.resize(c.kv_dim);
    hb_.resize(c.hidden); hb2_.resize(c.hidden);
    scores_.resize(c.max_ctx);
}

void FloatModel::reset() { std::fill(kcache_.begin(), kcache_.end(), 0.f); std::fill(vcache_.begin(), vcache_.end(), 0.f); }

void FloatModel::matvec(float* out, const float* W, const float* x, int rows, int cols) {
    pool_.run(rows, [&](int b, int e) {
        for (int r = b; r < e; r++) {
            const float* w = W + (size_t)r * cols;
            float acc[16] = {0};   // 16 independent sums so the loop vectorizes (cols % 16 == 0)
            for (int i = 0; i < cols; i += 16)
                for (int j = 0; j < 16; j++) acc[j] += w[i + j] * x[i + j];
            float s = 0.f;
            for (int j = 0; j < 16; j++) s += acc[j];
            out[r] = s;
        }
    });
}

static void rmsnorm(float* out, const float* x, const float* g, int n, double eps) {
    float ss = 0.f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / n + (float)eps);
    for (int i = 0; i < n; i++) out[i] = g[i] * (x[i] * inv);
}

static void rope(float* x, const float* cosv, const float* sinv, int head_dim) {
    int half = head_dim / 2;
    for (int i = 0; i < half; i++) {
        float a = x[i], b = x[i + half];
        x[i] = a * cosv[i] - b * sinv[i];
        x[i + half] = b * cosv[i] + a * sinv[i];
    }
}

void FloatModel::forward(int token, int pos, float* logits, HiddenSink* hidden) {
    const Config& c = c_;
    if (pos >= c.max_ctx) throw std::runtime_error("context longer than max_ctx");
    int D = c.dim, hd = c.head_dim, half = hd / 2, rep = c.n_heads / c.n_kv;
    std::copy(w_.embed.begin() + (size_t)token * D, w_.embed.begin() + (size_t)(token + 1) * D, x_.begin());
    if (hidden) hidden->push_back(x_);
    std::vector<float> cosv(half), sinv(half);
    rope_tables_f(c, pos, cosv.data(), sinv.data());
    float scale = 1.0f / std::sqrt((float)hd);

    for (int l = 0; l < c.n_layers; l++) {
        const FloatLayer& L = w_.layers[l];
        rmsnorm(xb_.data(), x_.data(), L.ln1.data(), D, c.eps);
        matvec(q_.data(), L.wq.data(), xb_.data(), D, D);
        matvec(k_.data(), L.wk.data(), xb_.data(), c.kv_dim, D);
        matvec(v_.data(), L.wv.data(), xb_.data(), c.kv_dim, D);
        for (int h = 0; h < c.n_heads; h++) rope(q_.data() + h * hd, cosv.data(), sinv.data(), hd);
        for (int h = 0; h < c.n_kv; h++) rope(k_.data() + h * hd, cosv.data(), sinv.data(), hd);
        float* kc = kcache_.data() + ((size_t)l * c.max_ctx) * c.kv_dim;
        float* vc = vcache_.data() + ((size_t)l * c.max_ctx) * c.kv_dim;
        std::copy(k_.begin(), k_.end(), kc + (size_t)pos * c.kv_dim);
        std::copy(v_.begin(), v_.end(), vc + (size_t)pos * c.kv_dim);

        for (int h = 0; h < c.n_heads; h++) {
            const float* q = q_.data() + h * hd;
            int kvh = h / rep;
            float mx = -INFINITY;
            for (int t = 0; t <= pos; t++) {
                const float* k = kc + (size_t)t * c.kv_dim + kvh * hd;
                float s = 0.f;
                for (int i = 0; i < hd; i++) s += q[i] * k[i];
                s *= scale;
                scores_[t] = s;
                mx = std::max(mx, s);
            }
            float sum = 0.f;
            for (int t = 0; t <= pos; t++) { scores_[t] = std::exp(scores_[t] - mx); sum += scores_[t]; }
            float* out = att_.data() + h * hd;
            std::fill(out, out + hd, 0.f);
            for (int t = 0; t <= pos; t++) {
                float p = scores_[t] / sum;
                const float* v = vc + (size_t)t * c.kv_dim + kvh * hd;
                for (int i = 0; i < hd; i++) out[i] += p * v[i];
            }
        }
        matvec(xb2_.data(), L.wo.data(), att_.data(), D, D);
        for (int i = 0; i < D; i++) x_[i] += xb2_[i];

        rmsnorm(xb_.data(), x_.data(), L.ln2.data(), D, c.eps);
        matvec(hb_.data(), L.wg.data(), xb_.data(), c.hidden, D);
        matvec(hb2_.data(), L.wu.data(), xb_.data(), c.hidden, D);
        for (int i = 0; i < c.hidden; i++) {
            float g = hb_[i];
            hb_[i] = (g / (1.0f + std::exp(-g))) * hb2_[i];
        }
        matvec(xb2_.data(), L.wd.data(), hb_.data(), D, c.hidden);
        for (int i = 0; i < D; i++) x_[i] += xb2_[i];
        for (int i = 0; i < D; i++) max_abs_residual = std::max(max_abs_residual, (double)std::fabs(x_[i]));
        if (hidden) hidden->push_back(x_);
    }
    rmsnorm(xb_.data(), x_.data(), w_.norm.data(), D, c.eps);
    if (hidden) hidden->push_back(xb_);
    matvec(logits, w_.embed.data(), xb_.data(), c.vocab, D);
}
