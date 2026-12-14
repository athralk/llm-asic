// Reads a .safetensors file (8-byte header length, JSON header, raw little-endian data).
#pragma once
#include <string>
#include <vector>
#include <map>

struct Tensor {
    std::string dtype;           // "BF16", "F32", ...
    std::vector<long long> shape;
    size_t begin = 0, end = 0;   // byte offsets into the data section
    long long numel() const { long long n = 1; for (auto d : shape) n *= d; return n; }
};

class SafeTensors {
public:
    explicit SafeTensors(const std::string& path);
    bool has(const std::string& name) const { return tensors_.count(name) != 0; }
    const Tensor& info(const std::string& name) const;
    // Returns the tensor as fp32 (bf16 → fp32 is exact). Checks the expected shape.
    std::vector<float> load_f32(const std::string& name, const std::vector<long long>& shape) const;

private:
    std::map<std::string, Tensor> tensors_;
    std::vector<char> data_;
};
