// Byte-level BPE tokenizer for SmolLM2 (tokenizer.json): encode and decode.
// Pre-tokenizer: Digits(individual) then the GPT-2 ByteLevel split. No BOS is added.
#pragma once
#include <string>
#include <unordered_map>
#include <vector>

class Tokenizer {
public:
    explicit Tokenizer(const std::string& tokenizer_json_path);
    std::vector<int> encode(const std::string& text) const;
    std::string decode(const std::vector<int>& ids) const;
    std::string decode_one(int id) const;
    int vocab_size() const { return (int)id_to_token_.size(); }

private:
    std::unordered_map<std::string, int> vocab_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int> merge_rank_;  // "a b" -> rank
    std::vector<bool> special_;
    std::string byte_to_unicode_[256];
    std::unordered_map<std::string, unsigned char> unicode_to_byte_;

    std::vector<int> bpe(const std::string& piece_bytes) const;
};
