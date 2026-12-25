// src/models/mistral5/narrow.hpp - the dense MXFP8 matrices kept in fewer bits on the card (anaelith). A window reads all of them
// once, so on a model whose windows are bound by the card's memory (Flash) the bytes are its time. A family (gdp_in, attn_qkv,
// shexp_up, ...: a tensor's name after its last dot) goes to 6, 5 or 4 bits as it loads (kernels::native_narrow_pack); a prompt
// widens each matrix back to the same weights in MXFP8 before its product.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

class Narrow {
public:
    ~Narrow() { close(); }
    /// The families' bits: "all=6,gdp_in=5", a number alone for all of them, 0 or 8 for none.
    bool parse(const std::string& spec, std::string& err);
    /// The bits `name` is kept in: 8 as the pack has it. A BF16 matrix (`bf16`) only by its own name, or 16.
    int bits(const std::string& name, bool bf16 = false) const;
    /// `family` stays as the pack has it.
    void keep(const std::string& family) { family_[family] = 8; }
    /// Reads the MXFP8 (or BF16) matrix [rows][K] at `off` of `fd` and packs it into `out` (kernels::native_narrow_bytes) on the
    /// current device.
    bool load(int fd, uint64_t off, int64_t rows, int64_t K, bool bf16, int bits, const std::string& name, void* out, std::string& err);
    /// The room of the reads given back, and a log line of what was packed.
    void close();

private:
    bool room(uint64_t bytes, std::string& err);

    int all_ = 8;
    std::map<std::string, int> family_;
    void* host_ = nullptr;
    void* dev_ = nullptr;     // a whole matrix as the pack has it
    double* err_ = nullptr;   // device: the squared error, the squares
    uint64_t dev_bytes_ = 0, was_ = 0, is_ = 0;
};

}  // namespace basalt::models::mistral5
