// src/core/expert_source_ahead.cpp - every expert read into the RAM copy's own layout beside the plan (FileExpertSource::read_ahead).
#include "expert_source_ahead.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <functional>
#include <utility>

namespace basalt::core {

FileExpertSource::Ahead::~Ahead() {
    stop.store(true);
    if (done.valid()) done.wait();
}

void FileExpertSource::Ahead::arena_drop() {
    stop.store(true);
    (void) wait();   // its readers write there
    passing.clear();
    arena.reset();
}

const std::string& FileExpertSource::Ahead::wait() {
    if (done.valid()) why = done.get();
    return why;
}

std::shared_ptr<FileExpertSource::Ahead> FileExpertSource::read_ahead(const FileRange& experts, int64_t n_layers, int64_t n_expert, std::string& err) {
    constexpr uint64_t kAfter = 2ull << 30;   // room after the experts for what a plan keeps there (the swaps' free places); untouched, it is no RAM
    auto a = std::make_shared<Ahead>();
    FileExpertSource& s = a->src;
    if (!s.open(experts, n_layers, n_expert, err)) return nullptr;
    const uint64_t page = std::max<uint64_t>(1, platform::system_page_size());
    std::vector<uint64_t> strides(s.layer_blob_bytes_.size()), each(s.expert_bytes_.size());
    const auto stride = [page](uint64_t bytes) { return detail::cache_complement_stride(bytes, page); };
    std::transform(s.layer_blob_bytes_.begin(), s.layer_blob_bytes_.end(), strides.begin(), stride);
    std::transform(s.expert_bytes_.begin(), s.expert_bytes_.end(), each.begin(), stride);
    if (!detail::make_cache_complement_plan(n_layers, n_expert, strides, {}, {}, a->offsets, a->bytes, err, each.empty() ? nullptr : &each)) return nullptr;
    if (!a->arena.allocate(a->bytes + kAfter, /*pin=*/false, !pin_reaches_cma(a->bytes + kAfter), /*all_devices=*/false)) {
        err = "no RAM for the experts";
        return nullptr;
    }
    // the arena may be the plan's own before the last of them lands: where it lies is known here once
    a->done = std::async(std::launch::async, [a = a.get(), base = a->arena.data(), n_layers, n_expert]() -> std::string {
        constexpr uint64_t kPass = 4ull << 30;   // between two passes it can be told to stop
        FileExpertSource& s = a->src;
        Loader loader(6);   // few: the plan's own small reads (a drafter, an image encoder) must not queue behind it
        loader.set_quiet(true);
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t n = n_layers * n_expert;
        for (int64_t i = 0; i < n && !a->stop.load();) {
            LoadPlan plan;
            const int file = plan.file(s.path_, s.file_);
            for (uint64_t pass = 0; i < n && pass < kPass; ++i) {
                const int64_t l = i / n_expert, e = i % n_expert;
                LoadItem it;
                it.file = file;
                it.off = s.file_off_ + s.blob_off_at(l, e);
                it.bytes = s.blob_bytes_at(l, e);
                it.host = base + a->offsets[(size_t) i];
                it.ready = std::make_shared<std::function<void()>>([a, bytes = it.bytes] { a->passing.add(bytes); });
                pass += it.bytes;
                plan.add(it);
            }
            if (!loader.run(plan, err)) return err;
        }
        a->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return a->stop.load() ? "told to stop" : "";
    });
    return a;
}

}  // namespace basalt::core
