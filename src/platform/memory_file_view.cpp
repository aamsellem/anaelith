// src/platform/memory_file_view.cpp - see FileViewKeeper in include/basalt/platform/memory.hpp.
#include "memory_internal.hpp"
#include "basalt/platform/file.hpp"

#include <fstream>
#include <sstream>
#include <string>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif

namespace basalt::platform {

uint64_t node_free_memory(const std::string& meminfo) {
    std::istringstream in(meminfo);
    std::string line;
    uint64_t free_b = 0, inactive = 0;
    bool seen = false;
    while (std::getline(in, line)) {
        if (line.rfind("MemFree:", 0) == 0) free_b = std::strtoull(line.c_str() + 8, nullptr, 10) * 1024, seen = true;
        else if (line.rfind("Inactive(file):", 0) == 0) inactive = std::strtoull(line.c_str() + 15, nullptr, 10) * 1024;
    }
    return seen ? free_b + inactive : 0;
}

#if defined(_WIN32)
FileViewKeeper::FileViewKeeper(int, const uint8_t*, uint64_t, uint64_t, uint64_t) {}
FileViewKeeper::~FileViewKeeper() = default;
#else
FileViewKeeper::FileViewKeeper(int fd, const uint8_t* base, uint64_t off, uint64_t bytes, uint64_t keep) {
    fd = dup(fd);   // the caller may close its own
    thread_ = std::thread([this, fd, base, off, bytes, keep] {
        constexpr uint64_t kPage = 4096, kChunk = 256ull << 20, kAgain = 512ull << 20;
        const uint64_t lo = (off + kPage - 1) / kPage * kPage, hi = (off + bytes) / kPage * kPage;
        const auto reading = [] {
            std::ifstream in("/proc/meminfo");
            std::ostringstream text;
            text << in.rdbuf();
            return node_free_memory(text.str());
        };
        uint64_t after = UINT64_MAX;   // the reading a give-back left: memory others hold is not asked for again and again
        bool said = false;
        std::unique_lock<std::mutex> lk(mu_);
        while (!cv_.wait_for(lk, std::chrono::milliseconds(50), [this] { return stop_.load(); })) {
            const uint64_t now = reading();
            if (now == 0 || now >= keep || (after != UINT64_MAX && now + kAgain > after)) continue;
            for (uint64_t at = lo; at < hi && !stop_; at += kChunk)
                (void) madvise(const_cast<uint8_t*>(base) + at, (size_t) std::min(kChunk, hi - at), MADV_DONTNEED);
            advise_dontneed(fd, 0, 0);   // the whole file: what a load read through the cache beside those bytes counts as much
            after = reading();
            if (!said)
                basalt::log::info("basalt", "file experts: cached pages given back at %llu MiB free (%llu after), %llu MiB kept free",
                                  (unsigned long long) (now >> 20), (unsigned long long) (after >> 20), (unsigned long long) (keep >> 20));
            said = true;
        }
        if (fd >= 0) close(fd);
    });
}

FileViewKeeper::~FileViewKeeper() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}
#endif

}  // namespace basalt::platform
