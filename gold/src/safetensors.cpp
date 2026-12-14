#include "safetensors.hpp"
#include "json.hpp"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

SafeTensors::SafeTensors(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    uint64_t n = 0;
    f.read((char*)&n, 8);
    std::string header(n, '\0');
    f.read(&header[0], (std::streamsize)n);
    json::Value h = json::parse(header);
    for (auto& [name, v] : h.obj) {
        if (name == "__metadata__") continue;
        Tensor t;
        t.dtype = v["dtype"].as_str();
        for (auto& d : v["shape"].arr) t.shape.push_back(d.as_int());
        t.begin = (size_t)v["data_offsets"][0].as_int();
        t.end = (size_t)v["data_offsets"][1].as_int();
        tensors_[name] = t;
    }
    f.seekg(0, std::ios::end);
    size_t total = (size_t)f.tellg() - 8 - n;
    f.seekg((std::streamoff)(8 + n));
    data_.resize(total);
    f.read(data_.data(), (std::streamsize)total);
    if (!f) throw std::runtime_error("short read in " + path);
}

const Tensor& SafeTensors::info(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("tensor not found: " + name);
    return it->second;
}

std::vector<float> SafeTensors::load_f32(const std::string& name, const std::vector<long long>& shape) const {
    const Tensor& t = info(name);
    if (t.shape != shape) throw std::runtime_error("unexpected shape for " + name);
    std::vector<float> out((size_t)t.numel());
    const char* src = data_.data() + t.begin;
    if (t.dtype == "BF16") {
        if (t.end - t.begin != out.size() * 2) throw std::runtime_error("bad size for " + name);
        for (size_t i = 0; i < out.size(); i++) {
            uint16_t b;
            std::memcpy(&b, src + 2 * i, 2);
            uint32_t u = (uint32_t)b << 16;
            std::memcpy(&out[i], &u, 4);
        }
    } else if (t.dtype == "F32") {
        if (t.end - t.begin != out.size() * 4) throw std::runtime_error("bad size for " + name);
        std::memcpy(out.data(), src, out.size() * 4);
    } else {
        throw std::runtime_error("unsupported dtype " + t.dtype + " for " + name);
    }
    return out;
}
