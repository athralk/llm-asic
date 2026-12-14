// Minimal JSON reader: enough for config.json, tokenizer.json and safetensors headers.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace json {

struct Value {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Value> arr;
    std::vector<std::pair<std::string, Value>> obj;
    std::map<std::string, size_t> index;

    bool has(const std::string& k) const { return index.count(k) != 0; }
    const Value& operator[](const std::string& k) const {
        auto it = index.find(k);
        if (it == index.end()) throw std::runtime_error("json: missing key " + k);
        return obj[it->second].second;
    }
    const Value& operator[](size_t i) const { return arr.at(i); }
    size_t size() const { return type == Array ? arr.size() : obj.size(); }
    long long as_int() const { return (long long)num; }
    double as_num() const { return num; }
    const std::string& as_str() const { return str; }
    bool is_null() const { return type == Null; }
};

class Parser {
public:
    explicit Parser(const std::string& s) : s_(s) {}
    Value parse() {
        Value v = value();
        ws();
        if (p_ != s_.size()) fail("trailing characters");
        return v;
    }

private:
    const std::string& s_;
    size_t p_ = 0;

    [[noreturn]] void fail(const char* what) {
        throw std::runtime_error(std::string("json: ") + what + " at offset " + std::to_string(p_));
    }
    void ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\r' || s_[p_] == '\t')) p_++;
    }
    char peek() { ws(); if (p_ >= s_.size()) fail("unexpected end"); return s_[p_]; }
    void expect(char c) { if (peek() != c) fail("unexpected character"); p_++; }

    Value value() {
        char c = peek();
        Value v;
        if (c == '{') {
            v.type = Value::Object; p_++;
            if (peek() == '}') { p_++; return v; }
            for (;;) {
                if (peek() != '"') fail("expected key");
                std::string k = string();
                expect(':');
                v.index[k] = v.obj.size();
                v.obj.emplace_back(std::move(k), value());
                char d = peek(); p_++;
                if (d == '}') break;
                if (d != ',') fail("expected , or }");
            }
        } else if (c == '[') {
            v.type = Value::Array; p_++;
            if (peek() == ']') { p_++; return v; }
            for (;;) {
                v.arr.push_back(value());
                char d = peek(); p_++;
                if (d == ']') break;
                if (d != ',') fail("expected , or ]");
            }
        } else if (c == '"') {
            v.type = Value::String; v.str = string();
        } else if (s_.compare(p_, 4, "true") == 0) { v.type = Value::Bool; v.b = true; p_ += 4; }
        else if (s_.compare(p_, 5, "false") == 0) { v.type = Value::Bool; p_ += 5; }
        else if (s_.compare(p_, 4, "null") == 0) { p_ += 4; }
        else {
            size_t start = p_;
            while (p_ < s_.size() && (isdigit((unsigned char)s_[p_]) || s_[p_] == '-' || s_[p_] == '+' ||
                                      s_[p_] == '.' || s_[p_] == 'e' || s_[p_] == 'E')) p_++;
            if (start == p_) fail("bad value");
            v.type = Value::Number; v.num = std::stod(s_.substr(start, p_ - start));
        }
        return v;
    }

    static void put_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) out += (char)cp;
        else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) {
            out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
        } else {
            out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F));
            out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
        }
    }
    uint32_t hex4() {
        if (p_ + 4 > s_.size()) fail("bad \\u escape");
        uint32_t v = (uint32_t)std::stoul(s_.substr(p_, 4), nullptr, 16);
        p_ += 4;
        return v;
    }
    std::string string() {
        expect('"');
        std::string out;
        while (p_ < s_.size() && s_[p_] != '"') {
            char c = s_[p_++];
            if (c != '\\') { out += c; continue; }
            char e = s_[p_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && p_ + 6 <= s_.size() && s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                        p_ += 2;
                        uint32_t lo = hex4();
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    put_utf8(out, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
        if (p_ >= s_.size()) fail("unterminated string");
        p_++;
        return out;
    }
};

inline Value parse(const std::string& s) { return Parser(s).parse(); }

}  // namespace json
