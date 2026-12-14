// The integer-only forward pass: the golden model. Every arithmetic step is an iops:: call.
#include "qmodel.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

using namespace iops;

IntModel::IntModel(const QModel& q, Pool& pool) : q_(q), pool_(pool) {
    const Config& c = q.c;
    int big = std::max(c.dim, c.hidden);
    r_.resize(c.dim);
    xq_.resize(big); hq_.resize(c.hidden); qq_.resize(c.dim); attq_.resize(c.dim);
    z_.resize(big);
    qv_.resize(c.dim); kv_.resize(c.kv_dim); vv_.resize(c.kv_dim); att_.resize(c.dim); delta_.resize(c.dim);
    gate_.resize(c.hidden); up_.resize(c.hidden); h_.resize(c.hidden);
    qscale_.resize(c.n_heads);
    kcache_.assign((size_t)c.n_layers * c.max_ctx * c.kv_dim, 0);
    vcache_.assign(kcache_.size(), 0);
    kscale_.assign((size_t)c.n_layers * c.max_ctx * c.n_kv, QScale{});
    vscale_.assign(kscale_.size(), QScale{});
    scores_.resize((size_t)c.n_heads * c.max_ctx);
    ebuf_.resize((size_t)c.n_heads * c.max_ctx);
    acc_.resize((size_t)c.n_heads * c.head_dim);
}

void IntModel::reset() {
    std::fill(kcache_.begin(), kcache_.end(), 0);
    std::fill(vcache_.begin(), vcache_.end(), 0);
    std::fill(kscale_.begin(), kscale_.end(), QScale{});
    std::fill(vscale_.begin(), vscale_.end(), QScale{});
}

void IntModel::linear(const QLinear& L, const int16_t* x, QScale xs, int frac_out, int64_t* out) {
    pool_.run(L.rows, [&](int b, int e) {
        for (int r = b; r < e; r++) {
            int64_t acc = dotw(L.w.data() + (size_t)r * L.cols, x, L.cols);
            out[r] = linear_out(acc, L.m[r], L.k[r], xs, frac_out);
        }
    });
}

void IntModel::forward(int token, int pos, int64_t* logits, HiddenSink* hidden, Trace* tr) {
    const QModel& q = q_;
    const Config& c = q.c;
    if (pos >= c.max_ctx) throw std::runtime_error("context longer than max_ctx");
    const int D = c.dim, hd = c.head_dim, half = hd / 2, rep = c.n_heads / c.n_kv, FR = q.FR;
    const std::string tp = "t" + std::to_string(pos) + ".";
    auto to_float = [&](std::vector<float>& out) {
        out.resize(D);
        for (int i = 0; i < D; i++) out[i] = (float)std::ldexp((double)r_[i], -FR);
    };

    // Embedding: r = e_q * m * 2^-k, as FR fixed point.
    {
        const int8_t* e = q.embed.w.data() + (size_t)token * D;
        uint32_t m = q.embed.m[token];
        int k = q.embed.k[token];
        for (int i = 0; i < D; i++) r_[i] = res_add(0, rshr((int64_t)e[i] * m, k - FR), &saturations);
    }
    if (hidden) { hidden->emplace_back(); to_float(hidden->back()); }
    if (tr) tr->put(tp + "embed", r_.data(), D);

    const int16_t* cs = q.luts.rope_cos + (size_t)pos * half;
    const int16_t* sn = q.luts.rope_sin + (size_t)pos * half;

    for (int l = 0; l < c.n_layers; l++) {
        const QLayer& L = q.layers[l];
        const std::string lp = tp + "L" + std::to_string(l) + ".";

        // ---- attention ----
        QScale xs = rmsnorm_q(r_.data(), L.ln1.g.data(), L.ln1.s, D, q.sqrt_dim, q.epsq, q.luts, q.qmax[SITE_LN1], z_.data(), xq_.data());
        linear(L.wq, xq_.data(), xs, FL, qv_.data());
        linear(L.wk, xq_.data(), xs, FL, kv_.data());
        linear(L.wv, xq_.data(), xs, FL, vv_.data());
        for (int h = 0; h < c.n_heads; h++) rope_q(qv_.data() + h * hd, half, cs, sn);
        for (int h = 0; h < c.n_kv; h++) rope_q(kv_.data() + h * hd, half, cs, sn);

        int8_t* kc = kcache_.data() + (size_t)l * c.max_ctx * c.kv_dim;
        int8_t* vc = vcache_.data() + (size_t)l * c.max_ctx * c.kv_dim;
        QScale* ks = kscale_.data() + (size_t)l * c.max_ctx * c.n_kv;
        QScale* vs = vscale_.data() + (size_t)l * c.max_ctx * c.n_kv;
        for (int h = 0; h < c.n_heads; h++) qscale_[h] = quantize(qv_.data() + h * hd, hd, FL, 127, qq_.data() + h * hd);
        for (int h = 0; h < c.n_kv; h++) {
            ks[pos * c.n_kv + h] = quantize(kv_.data() + h * hd, hd, FL, 127, kc + (size_t)pos * c.kv_dim + h * hd);
            vs[pos * c.n_kv + h] = quantize(vv_.data() + h * hd, hd, FL, 127, vc + (size_t)pos * c.kv_dim + h * hd);
        }
        if (tr) {
            tr->put(lp + "ln1.x", xq_.data(), D); tr->put(lp + "ln1.scale", xs);
            tr->put(lp + "q", qv_.data(), D); tr->put(lp + "k", kv_.data(), c.kv_dim); tr->put(lp + "v", vv_.data(), c.kv_dim);
        }

        int T = pos + 1;
        pool_.run(c.n_heads, [&](int b, int e) {
            for (int h = b; h < e; h++) {
                int kvh = h / rep;
                int64_t* sc = scores_.data() + (size_t)h * c.max_ctx;
                for (int t = 0; t < T; t++) {
                    int32_t dot = dot8(qq_.data() + h * hd, kc + (size_t)t * c.kv_dim + kvh * hd, hd);
                    sc[t] = score_q(dot, qscale_[h], ks[t * c.n_kv + kvh]);
                }
                attend_values(
                    sc, T, [&](int t) { return (const int8_t*)(vc + (size_t)t * c.kv_dim + kvh * hd); },
                    [&](int t) { return vs[t * c.n_kv + kvh]; }, hd, q.luts, ebuf_.data() + (size_t)h * c.max_ctx,
                    acc_.data() + (size_t)h * hd, att_.data() + h * hd);
            }
        });
        QScale as = quantize(att_.data(), D, FL, q.qmax[SITE_ATT], attq_.data());
        linear(L.wo, attq_.data(), as, FR, delta_.data());
        for (int i = 0; i < D; i++) r_[i] = res_add(r_[i], delta_[i], &saturations);
        if (tr) {
            tr->put(lp + "scores", scores_.data(), T);  // head 0
            tr->put(lp + "att", att_.data(), D);
            tr->put(lp + "o", delta_.data(), D);
            tr->put(lp + "resid1", r_.data(), D);
        }

        // ---- MLP ----
        xs = rmsnorm_q(r_.data(), L.ln2.g.data(), L.ln2.s, D, q.sqrt_dim, q.epsq, q.luts, q.qmax[SITE_LN2], z_.data(), xq_.data());
        linear(L.wg, xq_.data(), xs, FL, gate_.data());
        linear(L.wu, xq_.data(), xs, FL, up_.data());
        for (int i = 0; i < c.hidden; i++) h_[i] = silu_q(gate_[i], q.luts) * up_[i];   // 2*FL fractional bits
        QScale hs = quantize(h_.data(), c.hidden, 2 * FL, q.qmax[SITE_H], hq_.data());
        linear(L.wd, hq_.data(), hs, FR, delta_.data());
        for (int i = 0; i < D; i++) r_[i] = res_add(r_[i], delta_[i], &saturations);
        if (tr) {
            tr->put(lp + "ln2.x", xq_.data(), D); tr->put(lp + "ln2.scale", xs);
            tr->put(lp + "gate", gate_.data(), c.hidden); tr->put(lp + "up", up_.data(), c.hidden);
            tr->put(lp + "h.x", hq_.data(), c.hidden); tr->put(lp + "h.scale", hs);
            tr->put(lp + "down", delta_.data(), D);
            tr->put(lp + "resid2", r_.data(), D);
        }
        if (hidden) { hidden->emplace_back(); to_float(hidden->back()); }
    }

    QScale xs = rmsnorm_q(r_.data(), q.norm.g.data(), q.norm.s, D, q.sqrt_dim, q.epsq, q.luts, q.qmax[SITE_HEAD], z_.data(), xq_.data());
    if (hidden) {
        hidden->emplace_back(D);
        for (int i = 0; i < D; i++)
            hidden->back()[i] = (float)std::ldexp((double)xq_[i] * xs.m, xs.e);
    }
    linear(q.embed, xq_.data(), xs, FL, logits);
    if (tr) { tr->put(tp + "norm.x", xq_.data(), D); tr->put(tp + "norm.scale", xs); tr->put(tp + "logits", logits, c.vocab); }
}
