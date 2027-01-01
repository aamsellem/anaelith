// tests/core/expert_tier_early_test.cpp - a tier that answers before its RAM experts are all read (ExpertTierSpec::early): the start's
// pass holds the card's copies, whoever asks for another expert gets its bytes at once, from any thread, and the tier ends whole; a tier
// dropped while it is being read leaves nothing behind.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace basalt;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 4, kExperts = 256, kSlots = 24, kDim = 256, kQ4K = 12;

bool verify_resident_bytes(const core::ExpertTier& tier, const std::vector<uint8_t>& data, uint64_t blob, int& checked) {
    checked = 0;
    std::vector<uint8_t> back(blob);
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e) {
            const core::ExpertTier::Source src = tier.locate(l, e);
            if (!src.dev) continue;
            if (cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            if (std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) != 0) return false;
            ++checked;
        }
    return true;
}

std::unique_ptr<core::ExpertTier> start(const std::string& path, int fd, size_t bytes, uint64_t blob, float* h_rows, bool early, uint64_t& planned) {
    core::ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "test";
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.top_k = 1;
    spec.n_embd = kDim;
    spec.n_ff = kDim;
    for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
    spec.path = path;
    spec.fd = fd;
    spec.range = core::FileRange(path, 0, bytes);
    spec.diag_tier_ram = kExperts;
    spec.diag_tier_vram = kSlots;
    spec.early = early;
    auto tier = std::make_unique<core::ExpertTier>(spec);
    core::LoadPlan plan;
    std::string err;
    core::ExpertTier::Reserve reserve;
    bool ok = tier->open(reserve, h_rows, plan, err);
    planned = plan.counted();
    if (ok) {
        core::Loader loader;
        ok = loader.run(plan, err) && tier->attach(err);
    }
    if (!ok) std::fprintf(stderr, "open: %s\n", err.c_str());
    CHECK(ok);
    return ok ? std::move(tier) : nullptr;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_early_test: no GPU, skipped\n");
        return 77;
    }
    const uint64_t blob = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim).bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_early_test.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * blob);
    {
        uint64_t s = 23;
        for (uint8_t& b : data) s = s * 6364136223846793005ull + 1442695040888963407ull, b = (uint8_t) (s >> 33);
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;
    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    const auto same = [&](const core::ExpertTier& t, int l, int e) {
        const uint8_t* p = t.host_blob(l, e);
        return p != nullptr && std::memcmp(p, data.data() + ((size_t) l * kExperts + e) * blob, (size_t) blob) == 0;
    };
    uint64_t whole = 0, first = 0;
    if (auto t = start(path, fd, data.size(), blob, h_rows, false, whole)) CHECK(t->landed());
    for (int round = 0; round < 6; ++round) {
        auto t = start(path, fd, data.size(), blob, h_rows, true, first);
        if (!t) return 1;
        CHECK(first < whole);   // the card's experts alone
        // eight visits at once, each of experts of its own and of the others'
        std::atomic<int> bad{0};
        std::vector<std::thread> visits;
        for (int v = 0; v < 8; ++v)
            visits.emplace_back([&, v] {
                uint64_t s = 977 * (uint64_t) (v / 2 + 1) + (uint64_t) round;
                for (int i = 0; i < 40; ++i) {
                    int32_t ids[6];
                    for (int32_t& id : ids) s = s * 6364136223846793005ull + 1442695040888963407ull, id = (int32_t) ((s >> 33) % kExperts);
                    const int l = i % kLayers;
                    t->need(l, ids, 6);
                    for (const int32_t id : ids) bad += !same(*t, l, id);
                }
            });
        for (std::thread& v : visits) v.join();
        CHECK(bad.load() == 0);
        if (round % 2) continue;   // dropped while it may still be read
        t->await_landed();
        CHECK(t->landed());
        int wrong = 0, checked = 0;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) wrong += !same(*t, l, e);
        CHECK(wrong == 0);
        CHECK(verify_resident_bytes(*t, data, blob, checked));
        CHECK(checked == kLayers * kSlots);
    }
    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::remove(path.c_str());
    std::printf(g_fail ? "expert_tier_early_test: %d FAILED\n" : "expert_tier_early_test: ok\n", g_fail);
    return g_fail ? 1 : 0;
}
