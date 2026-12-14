// gold: the SmolLM2 golden-model tool. Commands are listed in usage().
#include "json.hpp"
#include "model.hpp"
#include "qmodel.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

struct Args {
    std::map<std::string, std::string> opt;
    std::vector<std::string> pos;
    std::string get(const std::string& k, const std::string& d) const { auto it = opt.find(k); return it == opt.end() ? d : it->second; }
    int geti(const std::string& k, int d) const { return std::stoi(get(k, std::to_string(d))); }
};

Args parse_args(int argc, char** argv, int from) {
    Args a;
    for (int i = from; i < argc; i++) {
        std::string s = argv[i];
        if (s.rfind("--", 0) == 0) {
            std::string k = s.substr(2);
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) a.opt[k] = argv[++i];
            else a.opt[k] = "1";
        } else a.pos.push_back(s);
    }
    return a;
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::vector<std::string> read_lines(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<std::string> out;
    std::string s;
    while (std::getline(f, s)) if (!s.empty()) out.push_back(s);
    return out;
}

template <class T> int argmax(const T* v, int n) { return (int)(std::max_element(v, v + n) - v); }

// A model behind one interface: float or integer, producing float logits.
class Runner {
public:
    Runner(const std::string& mode, const Config& c, const std::string& dir, const std::string& qpath, Pool& pool) : c_(c) {
        if (mode == "float") {
            fw_ = std::make_unique<FloatWeights>(FloatWeights::load(dir + "/model.safetensors", c));
            fm_ = std::make_unique<FloatModel>(c, *fw_, pool);
        } else if (mode == "int") {
            qm_ = std::make_unique<QModel>(QModel::load(qpath, c));
            im_ = std::make_unique<IntModel>(*qm_, pool);
            il_.resize(c.vocab);
        } else throw std::runtime_error("unknown --mode " + mode + " (float or int)");
    }
    bool is_int() const { return im_ != nullptr; }
    void reset() { if (fm_) fm_->reset(); else im_->reset(); }
    // logits as float; for the integer model also returns its exact int64 logits in il().
    void forward(int tok, int pos, float* logits, HiddenSink* hidden = nullptr, Trace* tr = nullptr) {
        if (fm_) { fm_->forward(tok, pos, logits, hidden); return; }
        im_->forward(tok, pos, il_.data(), hidden, tr);
        for (int i = 0; i < c_.vocab; i++) logits[i] = (float)std::ldexp((double)il_[i], -iops::FL);
    }
    const std::vector<int64_t>& il() const { return il_; }
    long long saturations() const { return im_ ? im_->saturations : 0; }
    FloatModel* float_model() { return fm_.get(); }

private:
    const Config& c_;
    std::unique_ptr<FloatWeights> fw_;
    std::unique_ptr<FloatModel> fm_;
    std::unique_ptr<QModel> qm_;
    std::unique_ptr<IntModel> im_;
    std::vector<int64_t> il_;
};

// Reference sequences and logits, from PyTorch (ref dir) or from our own float model.
struct Ref {
    struct Seq { std::vector<int> ids; int prompt_len = 0; std::vector<float> logits; };  // logits [T x vocab]
    std::vector<Seq> seqs;
    std::vector<std::vector<std::vector<float>>> hidden;  // prompt 0: [n][T][dim], may be empty
};

Ref load_ref(const std::string& dir, const Config& c) {
    std::ifstream mf(dir + "/meta.json");
    if (!mf) throw std::runtime_error("cannot open " + dir + "/meta.json");
    std::stringstream ss;
    ss << mf.rdbuf();
    json::Value meta = json::parse(ss.str());
    if (meta["vocab"].as_int() != c.vocab) throw std::runtime_error("vocab mismatch in reference");
    std::ifstream ids(dir + "/ids.bin", std::ios::binary), lg(dir + "/logits.bin", std::ios::binary);
    if (!ids || !lg) throw std::runtime_error("missing ids.bin or logits.bin in " + dir);
    Ref r;
    for (auto& p : meta["prompts"].arr) {
        Ref::Seq s;
        int T = (int)p["total_len"].as_int();
        s.prompt_len = (int)p["prompt_len"].as_int();
        s.ids.resize(T);
        ids.read((char*)s.ids.data(), (std::streamsize)T * 4);
        s.logits.resize((size_t)T * c.vocab);
        lg.read((char*)s.logits.data(), (std::streamsize)s.logits.size() * 4);
        r.seqs.push_back(std::move(s));
    }
    if (!ids || !lg) throw std::runtime_error("short read in reference files");
    std::ifstream hf(dir + "/hidden.bin", std::ios::binary);
    if (hf && meta.has("hidden_count")) {
        int n = (int)meta["hidden_count"].as_int(), T = (int)r.seqs[0].ids.size();
        r.hidden.assign(n, std::vector<std::vector<float>>(T, std::vector<float>(c.dim)));
        for (int i = 0; i < n; i++)
            for (int t = 0; t < T; t++) hf.read((char*)r.hidden[i][t].data(), (std::streamsize)c.dim * 4);
    }
    return r;
}

// Greedy generation with the float model, as an in-process reference.
Ref self_ref(Runner& fl, const Tokenizer& tok, const std::vector<std::string>& prompts, int n, const Config& c) {
    Ref r;
    for (auto& p : prompts) {
        Ref::Seq s;
        s.ids = tok.encode(p);
        s.prompt_len = (int)s.ids.size();
        int T = s.prompt_len + n;
        s.logits.resize((size_t)T * c.vocab);
        fl.reset();
        for (int t = 0; t < T; t++) {
            fl.forward(s.ids[t], t, s.logits.data() + (size_t)t * c.vocab);
            if (t + 1 >= (int)s.ids.size() && t + 1 < T) s.ids.push_back(argmax(s.logits.data() + (size_t)t * c.vocab, c.vocab));
        }
        r.seqs.push_back(std::move(s));
    }
    return r;
}

double log_softmax_at(const float* l, int n, int idx, double* lse_out = nullptr) {
    double mx = *std::max_element(l, l + n), s = 0;
    for (int i = 0; i < n; i++) s += std::exp((double)l[i] - mx);
    double lse = mx + std::log(s);
    if (lse_out) *lse_out = lse;
    return l[idx] - lse;
}

// Teacher-forced comparison of `test` against the reference, plus free-running greedy match.
void compare(Runner& test, const Ref& ref, const Config& c, const Tokenizer& tok, bool verbose) {
    long long pos_n = 0, agree = 0;
    double kl_sum = 0, nll_ref = 0, nll_test = 0, max_abs = 0, sum_abs = 0;
    long long nll_n = 0, free_match = 0, free_total = 0;
    std::vector<float> lg(c.vocab);
    std::vector<double> pr(c.vocab);
    for (size_t si = 0; si < ref.seqs.size(); si++) {
        const Ref::Seq& s = ref.seqs[si];
        int T = (int)s.ids.size();
        HiddenSink hid;
        test.reset();
        long long a_seq = 0;
        for (int t = 0; t < T; t++) {
            HiddenSink h1;
            test.forward(s.ids[t], t, lg.data(), (si == 0 && !ref.hidden.empty()) ? &h1 : nullptr);
            if (!h1.empty()) for (size_t i = 0; i < h1.size(); i++) { if (hid.size() <= i) hid.emplace_back(); hid[i].insert(hid[i].end(), h1[i].begin(), h1[i].end()); }
            const float* rl = s.logits.data() + (size_t)t * c.vocab;
            int ra = argmax(rl, c.vocab), ta = argmax(lg.data(), c.vocab);
            pos_n++;
            if (ra == ta) { agree++; a_seq++; }
            double rlse, tlse;
            log_softmax_at(rl, c.vocab, 0, &rlse);
            log_softmax_at(lg.data(), c.vocab, 0, &tlse);
            double kl = 0;
            for (int i = 0; i < c.vocab; i++) {
                double lp = rl[i] - rlse, lq = lg[i] - tlse;
                double p = std::exp(lp);
                kl += p * (lp - lq);
                double d = std::fabs((double)lg[i] - rl[i]);
                max_abs = std::max(max_abs, d);
                sum_abs += d;
            }
            kl_sum += kl;
            if (t + 1 < T) { nll_ref -= rl[s.ids[t + 1]] - rlse; nll_test -= lg[s.ids[t + 1]] - tlse; nll_n++; }
        }
        // free-running greedy from the prompt
        test.reset();
        int pos = 0, match = 0, gen = T - s.prompt_len;
        for (int t = 0; t < s.prompt_len; t++) test.forward(s.ids[t], pos++, lg.data());
        bool ok = true;
        for (int g = 0; g < gen && ok; g++) {
            int nx = argmax(lg.data(), c.vocab);
            if (nx == s.ids[s.prompt_len + g]) { match++; test.forward(nx, pos++, lg.data()); } else ok = false;
        }
        free_match += match;
        free_total += gen;
        if (verbose)
            std::printf("  prompt %2zu: top-1 %5.1f%%  free-run match %2d/%d tokens\n", si, 100.0 * a_seq / T, match, gen);
        if (si == 0 && !hid.empty() && !ref.hidden.empty()) {
            std::printf("  hidden states, prompt 0 (relative L2 error vs reference):\n   ");
            for (size_t i = 0; i < hid.size() && i < ref.hidden.size(); i++) {
                double num = 0, den = 0;
                for (int t = 0; t < T; t++)
                    for (int d = 0; d < c.dim; d++) {
                        double a = hid[i][(size_t)t * c.dim + d], b = ref.hidden[i][t][d];
                        num += (a - b) * (a - b); den += b * b;
                    }
                std::printf(" %zu:%.1e", i, std::sqrt(num / std::max(den, 1e-30)));
            }
            std::printf("\n");
        }
    }
    std::printf("positions          %lld\n", pos_n);
    std::printf("top-1 agreement    %.2f%%\n", 100.0 * agree / pos_n);
    std::printf("mean KL(ref||test) %.5f nats\n", kl_sum / pos_n);
    std::printf("perplexity         ref %.3f   test %.3f\n", std::exp(nll_ref / nll_n), std::exp(nll_test / nll_n));
    std::printf("logit |diff|       max %.4f   mean %.5f\n", max_abs, sum_abs / ((double)pos_n * c.vocab));
    std::printf("free-run match     %lld / %lld generated tokens before first divergence\n", free_match, free_total);
    if (test.is_int()) std::printf("residual clamps    %lld\n", test.saturations());
    (void)tok;
}

void usage() {
    std::puts(
        "gold: SmolLM2 golden model (float reference + integer-only model of the chip)\n"
        "common options: --model DIR (models/SmolLM2-135M)  --q FILE (runs/q/model.q)  --threads N (16)\n"
        "  gold tok  \"text\"                        print token ids\n"
        "  gold quant [--prompts ref/prompts.txt] [--luts DIR] [--a16 h,head|all]\n"
        "                                         calibrate, quantize, write --q and the LUT .hex files\n"
        "  gold gen  [--mode float|int] [--n 64] \"prompt\"\n"
        "  gold agree [--n 64] [--prompts FILE]   integer model vs our float model (teacher-forced)\n"
        "  gold compare --ref DIR [--mode float|int]\n"
        "                                         compare against a PyTorch reference run\n"
        "  gold trace --out FILE [--n 8] \"prompt\" integer run, every intermediate written to FILE\n"
        "  gold bench [--n 128] [--threads-list 1,16]  decode tokens/s, float and int\n");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 2; }
    std::string cmd = argv[1];
    Args a = parse_args(argc, argv, 2);
    std::string dir = a.get("model", "models/SmolLM2-135M");
    std::string qpath = a.get("q", "runs/q/model.q");
    try {
        Tokenizer tok(dir + "/tokenizer.json");
        if (cmd == "tok") {
            for (int id : tok.encode(a.pos.at(0))) std::printf("%d ", id);
            std::printf("\n");
            return 0;
        }
        Config c = Config::load(dir + "/config.json");

        if (cmd == "bench") {
            int n = a.geti("n", 128);
            std::string prompt = a.pos.empty() ? "Once upon a time" : a.pos[0];
            std::vector<int> ids = tok.encode(prompt);
            std::stringstream tl(a.get("threads-list", "1,16"));
            std::string tstr;
            std::vector<float> lg(c.vocab);
            while (std::getline(tl, tstr, ',')) {
                int th = std::stoi(tstr);
                Pool pool(th);
                for (std::string mode : {"float", "int"}) {
                    Runner m(mode, c, dir, qpath, pool);
                    double best = 0;
                    for (int rep = 0; rep < 3; rep++) {
                        m.reset();
                        int pos = 0;
                        for (int t : ids) m.forward(t, pos++, lg.data());
                        double t0 = now();
                        for (int k = 0; k < n; k++) m.forward(argmax(lg.data(), c.vocab), pos++, lg.data());
                        best = std::max(best, n / (now() - t0));
                    }
                    std::printf("{\"engine\":\"gold-%s\",\"threads\":%d,\"new_tokens\":%d,\"decode_tok_s\":%.1f}\n",
                                mode.c_str(), th, n, best);
                    std::fflush(stdout);
                }
            }
            return 0;
        }

        Pool pool(a.geti("threads", 16));

        if (cmd == "quant") {
            FloatWeights w = FloatWeights::load(dir + "/model.safetensors", c);
            FloatModel fm(c, w, pool);
            std::vector<float> lg(c.vocab);
            for (auto& p : read_lines(a.get("prompts", "ref/prompts.txt"))) {
                std::vector<int> ids = tok.encode(p);
                fm.reset();
                int pos = 0;
                for (int t : ids) fm.forward(t, pos++, lg.data());
                for (int k = 0; k < 64; k++) fm.forward(argmax(lg.data(), c.vocab), pos++, lg.data());
            }
            QModel q = QModel::quantize(c, w, fm.max_abs_residual, a.get("a16", ""));
            std::string qdir = qpath.substr(0, qpath.find_last_of('/'));
            mkdir(qdir.c_str(), 0755);
            q.save(qpath);
            q.write_luts_hex(a.get("luts", qdir + "/luts"));
            std::printf("calibration: max |residual| = %.2f -> FR = %d fractional bits (epsq = %lld)\nactivations:",
                        fm.max_abs_residual, q.FR, (long long)q.epsq);
            for (int i = 0; i < NSITE; i++) std::printf(" %s=int%d", SITE_NAMES[i], q.qmax[i] == 127 ? 8 : 16);
            std::printf("\n");
            std::printf("wrote %s and %s/*.hex\n", qpath.c_str(), a.get("luts", qdir + "/luts").c_str());
            return 0;
        }

        if (cmd == "gen" || cmd == "trace") {
            std::string mode = cmd == "trace" ? "int" : a.get("mode", "float");
            Runner m(mode, c, dir, qpath, pool);
            std::unique_ptr<Trace> tr;
            if (cmd == "trace") tr = std::make_unique<Trace>(a.get("out", "runs/trace.bin"));
            std::vector<int> ids = tok.encode(a.pos.at(0));
            int n = a.geti("n", cmd == "trace" ? 8 : 64);
            std::vector<float> lg(c.vocab);
            std::fputs(tok.decode(ids).c_str(), stdout);
            int pos = 0;
            for (int t : ids) m.forward(t, pos++, lg.data(), nullptr, tr.get());
            double t0 = now();
            for (int k = 0; k < n; k++) {
                int nx = argmax(lg.data(), c.vocab);
                std::fputs(tok.decode_one(nx).c_str(), stdout);
                std::fflush(stdout);
                m.forward(nx, pos++, lg.data(), nullptr, tr.get());
            }
            std::fprintf(stderr, "\n[%s: %d prompt tokens, %d generated, %.1f tok/s]\n", mode.c_str(), (int)ids.size(), n,
                         n / (now() - t0));
            return 0;
        }

        if (cmd == "agree") {
            Runner fl("float", c, dir, qpath, pool);
            Ref ref = self_ref(fl, tok, read_lines(a.get("prompts", "ref/prompts.txt")), a.geti("n", 64), c);
            Runner im("int", c, dir, qpath, pool);
            std::printf("integer golden model vs C++ float model\n");
            compare(im, ref, c, tok, a.opt.count("verbose") != 0);
            return 0;
        }

        if (cmd == "compare") {
            Ref ref = load_ref(a.get("ref", "/mnt/d/LLM_ASIC/ref"), c);
            for (std::string mode : {"float", "int"}) {
                if (a.opt.count("mode") && a.get("mode", "") != mode) continue;
                Runner m(mode, c, dir, qpath, pool);
                std::printf("== C++ %s model vs PyTorch reference\n", mode.c_str());
                compare(m, ref, c, tok, true);
            }
            return 0;
        }

        usage();
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
