// src/models/mistral5/narrow.cpp - see narrow.hpp.
#include "models/mistral5/narrow.hpp"

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>

namespace basalt::models::mistral5 {
namespace {
constexpr uint64_t kChunk = 64ull << 20;   // of a read
}

bool Narrow::parse(const std::string& spec, std::string& err) {
    all_ = 8;
    family_.clear();
    std::stringstream ss(spec);
    for (std::string item; std::getline(ss, item, ',');) {
        if (item.empty()) continue;
        const size_t eq = item.find('=');
        const std::string name = eq == std::string::npos ? "all" : item.substr(0, eq), n = eq == std::string::npos ? item : item.substr(eq + 1);
        int b = n.size() == 1 ? n[0] - '0' : -1;
        if (b == 0) b = 8;
        if (b != 8 && (b < 4 || b > 6)) {
            err = "'" + item + "': the bits of a family are 4, 5, 6 or 8";
            return false;
        }
        if (name == "all") all_ = b;
        else family_[name] = b;
    }
    return true;
}

int Narrow::bits(const std::string& name, bool bf16) const {
    const size_t dot = name.rfind('.');
    const auto it = family_.find(dot == std::string::npos ? name : name.substr(dot + 1));
    const int b = it != family_.end() ? it->second : bf16 ? 8 : all_;
    return bf16 && b == 8 ? 16 : b;
}

bool Narrow::room(uint64_t bytes, std::string& err) {
    if (!host_ && cudaHostAlloc(&host_, kChunk, cudaHostAllocDefault) != cudaSuccess) host_ = nullptr;
    if (!err_ && cudaMalloc(&err_, 16) != cudaSuccess) err_ = nullptr;
    if (dev_bytes_ < bytes) {
        if (dev_) cudaFree(dev_);
        dev_bytes_ = cudaMalloc(&dev_, bytes) == cudaSuccess ? bytes : 0;
        if (!dev_bytes_) dev_ = nullptr;
    }
    if (host_ && err_ && dev_) return true;
    cudaGetLastError();
    err = "no room to pack the dense weights";
    return false;
}

bool Narrow::load(int fd, uint64_t off, int64_t rows, int64_t K, bool bf16, int bits, const std::string& name, void* out,
                  std::string& err) {
    const uint64_t bytes = (uint64_t) rows * (uint64_t) (K / 128) * (bf16 ? 256 : 132);
    if (!room(bytes, err)) return false;
    for (uint64_t at = 0; at < bytes; at += kChunk) {
        const uint64_t n = std::min(kChunk, bytes - at);
        if (!platform::pread_all(fd, host_, n, off + at)) {
            err = name + ": the read failed";
            return false;
        }
        if (cudaMemcpy(static_cast<uint8_t*>(dev_) + at, host_, n, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            err = name + ": the copy to the card failed";
            return false;
        }
    }
    double e[2] = {};
    cudaMemset(err_, 0, 16);
    kernels::native_narrow_pack(bits, dev_, bf16, out, (int) K, (int) rows, err_, nullptr);
    if (cudaMemcpy(e, err_, 16, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        err = name + ": the packing failed";
        return false;
    }
    was_ += bytes;
    is_ += kernels::native_narrow_bytes(bits, (int) K, (int) rows);
    // 6 bits hold E4M3's three mantissa bits, so what they lose is a block's small weights: far more than a hundredth or two is a
    // matrix the format does not suit
    if (const double rel = e[1] > 0 ? std::sqrt(e[0] / e[1]) : 0.0; bits == 6 && rel > 0.05)
        basalt::log::warn("basalt mistral5", "%s in 6 bits: a relative error of %.3f", name.c_str(), rel);
    return true;
}

void Narrow::close() {
    if (host_) cudaFreeHost(host_);
    if (dev_) cudaFree(dev_);
    if (err_) cudaFree(err_);
    host_ = dev_ = nullptr, err_ = nullptr, dev_bytes_ = 0;
    if (was_ > 0)
        basalt::log::info("basalt mistral5", "dense weights: %.2f GiB of the pack's kept in %.2f GiB on the card (BASALT_NARROW=0: as the pack has them)",
                          (double) was_ / (double) (1ull << 30), (double) is_ / (double) (1ull << 30));
    was_ = is_ = 0;
}

}  // namespace basalt::models::mistral5
