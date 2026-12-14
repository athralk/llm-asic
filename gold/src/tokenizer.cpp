#include "tokenizer.hpp"
#include "json.hpp"
#include <climits>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace {

std::string utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80) out += (char)cp;
    else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) {
        out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
    } else {
        out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F));
        out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
    }
    return out;
}

// Splits UTF-8 into code points, each with its byte span.
struct CP { uint32_t cp; size_t b, e; };
std::vector<CP> codepoints(const std::string& s) {
    std::vector<CP> out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i];
        int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        if (i + len > s.size()) len = 1;
        uint32_t cp = len == 1 ? c : len == 2 ? (c & 0x1F) : len == 3 ? (c & 0x0F) : (c & 0x07);
        for (int k = 1; k < len; k++) cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
        out.push_back({cp, i, i + len});
        i += len;
    }
    return out;
}

// Character classes for the GPT-2 split. ASCII is exact; other code points are
// approximated (Unicode spaces as space, other non-ASCII as letters).
bool is_space(uint32_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f' || c == 0x85 || c == 0xA0 ||
           c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F ||
           c == 0x205F || c == 0x3000;
}
bool is_digit(uint32_t c) { return c >= '0' && c <= '9'; }
bool is_letter(uint32_t c) {
    if (c < 0x80) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    return !is_space(c) && !(c >= 0x80 && c < 0xA0);
}
enum Cls { L, N, S, O };
Cls cls(uint32_t c) { return is_space(c) ? S : is_digit(c) ? N : is_letter(c) ? L : O; }

// GPT-2 pattern:  's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
void gpt2_split(const std::vector<CP>& cps, size_t lo, size_t hi, std::vector<std::pair<size_t, size_t>>& out) {
    size_t i = lo;
    auto run = [&](size_t j, Cls c) { while (j < hi && cls(cps[j].cp) == c) j++; return j; };
    while (i < hi) {
        uint32_t c = cps[i].cp;
        if (c == '\'' && i + 1 < hi) {
            uint32_t a = cps[i + 1].cp;
            if (a == 's' || a == 't' || a == 'm' || a == 'd') { out.push_back({i, i + 2}); i += 2; continue; }
            if (i + 2 < hi) {
                uint32_t b = cps[i + 2].cp;
                if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
                    out.push_back({i, i + 3}); i += 3; continue;
                }
            }
        }
        size_t j = i;
        if (c == ' ' && i + 1 < hi && cls(cps[i + 1].cp) != S) j = i + 1;
        Cls k = cls(cps[j].cp);
        if (k != S) { size_t e = run(j, k); out.push_back({i, e}); i = e; continue; }
        // whitespace run
        size_t e = run(i, S);
        if (e == hi || e - i == 1) { out.push_back({i, e}); i = e; }
        else { out.push_back({i, e - 1}); i = e - 1; }
    }
}

}  // namespace

Tokenizer::Tokenizer(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    json::Value t = json::parse(ss.str());
    const json::Value& model = t["model"];
    const json::Value& vocab = model["vocab"];
    id_to_token_.resize(vocab.size());
    special_.assign(vocab.size(), false);
    for (auto& [tok, id] : vocab.obj) {
        int i = (int)id.as_int();
        if (i >= (int)id_to_token_.size()) { id_to_token_.resize(i + 1); special_.resize(i + 1, false); }
        id_to_token_[i] = tok;
        vocab_[tok] = i;
    }
    for (auto& a : t["added_tokens"].arr)
        if (a["special"].b) special_.at((size_t)a["id"].as_int()) = true;
    const json::Value& merges = model["merges"];
    for (size_t r = 0; r < merges.size(); r++) {
        const json::Value& m = merges[r];
        std::string key = m.type == json::Value::String ? m.as_str() : m[0].as_str() + " " + m[1].as_str();
        merge_rank_.emplace(key, (int)r);
    }
    // GPT-2 byte <-> unicode table.
    int n = 0;
    for (int b = 0; b < 256; b++) {
        bool keep = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        uint32_t cp = keep ? (uint32_t)b : 256u + n++;
        byte_to_unicode_[b] = utf8(cp);
        unicode_to_byte_[byte_to_unicode_[b]] = (unsigned char)b;
    }
}

std::vector<int> Tokenizer::bpe(const std::string& bytes) const {
    std::vector<std::string> sym;
    for (unsigned char b : bytes) sym.push_back(byte_to_unicode_[b]);
    while (sym.size() > 1) {
        int best = INT_MAX;
        size_t at = 0;
        for (size_t i = 0; i + 1 < sym.size(); i++) {
            auto it = merge_rank_.find(sym[i] + " " + sym[i + 1]);
            if (it != merge_rank_.end() && it->second < best) { best = it->second; at = i; }
        }
        if (best == INT_MAX) break;
        sym[at] += sym[at + 1];
        sym.erase(sym.begin() + (long)at + 1);
    }
    std::vector<int> ids;
    for (auto& s : sym) {
        auto it = vocab_.find(s);
        if (it == vocab_.end()) throw std::runtime_error("tokenizer: symbol not in vocabulary");
        ids.push_back(it->second);
    }
    return ids;
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    std::vector<CP> cps = codepoints(text);
    // Digits(individual_digits=true): every digit is its own piece; the rest is split by GPT-2's pattern.
    std::vector<std::pair<size_t, size_t>> pieces;
    size_t i = 0;
    while (i < cps.size()) {
        if (is_digit(cps[i].cp)) { pieces.push_back({i, i + 1}); i++; continue; }
        size_t j = i;
        while (j < cps.size() && !is_digit(cps[j].cp)) j++;
        gpt2_split(cps, i, j, pieces);
        i = j;
    }
    std::vector<int> ids;
    for (auto [b, e] : pieces) {
        std::string bytes = text.substr(cps[b].b, cps[e - 1].e - cps[b].b);
        for (int id : bpe(bytes)) ids.push_back(id);
    }
    return ids;
}

std::string Tokenizer::decode_one(int id) const {
    if (id < 0 || id >= (int)id_to_token_.size()) return "<?>";
    const std::string& tok = id_to_token_[id];
    if (special_[id]) return tok;
    std::string out;
    for (const CP& c : codepoints(tok)) {
        auto it = unicode_to_byte_.find(tok.substr(c.b, c.e - c.b));
        if (it != unicode_to_byte_.end()) out += (char)it->second;
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) out += decode_one(id);
    return out;
}
