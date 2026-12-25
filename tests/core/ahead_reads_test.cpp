// tests/core/ahead_reads_test.cpp - a file's blobs read ahead: the cyclic order a pass takes, and blobs queued as they become known, some
// passed over. Page-locked memory needs the CUDA runtime.
#include "basalt/core/ahead_reads.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL: %s\n", what), ++failures;
}
uint8_t byte_at(uint64_t i) { return (uint8_t) ((i * 2654435761u) >> 13); }
}  // namespace

int main() {
    using basalt::core::AheadReads;
    constexpr uint64_t kBlob = 70001, kStride = 80000, kHead = 777;   // neither a page nor aligned to one
    constexpr int kBlobs = 150;                                       // more than the ring holds
    char path[] = "./ahead_reads_test_XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) return std::printf("SKIP: no file to write here\n"), 77;
    std::vector<uint8_t> file(kHead + kStride * kBlobs);
    for (size_t i = 0; i < file.size(); ++i) file[i] = byte_at(i);
    const bool written = write(fd, file.data(), file.size()) == (ssize_t) file.size() && fsync(fd) == 0;
    unlink(path);
    if (!written) return std::printf("SKIP: the file was not written\n"), 77;
    const auto blob = [](int i) { return AheadReads::Blob{kHead + (uint64_t) i * kStride, kBlob}; };
    const auto same = [&](const uint8_t* p, int i) {
        if (!p) return false;
        const uint64_t off = blob(i).off;
        for (uint64_t k = 0; k < kBlob; ++k)
            if (p[k] != byte_at(off + k)) return false;
        return true;
    };
    cudaStream_t st = nullptr;
    if (cudaStreamCreate(&st) != cudaSuccess) return std::printf("SKIP: no CUDA device\n"), 77;
    AheadReads r;
    std::vector<AheadReads::Blob> order;
    for (int i = 0; i < kBlobs; ++i) order.push_back(blob(i));
    if (!r.start(fd, order)) return std::printf("SKIP: this file system reads only through its cache\n"), 77;
    bool ok = true;
    for (int pass = 0; pass < 2; ++pass)
        for (int i = pass; i < kBlobs; i += 1 + pass) ok = ok && same(r.take((size_t) i), i) && r.release_after(st);   // the second pass takes every other
    check(ok, "a cyclic order, twice, some passed over");
    cudaStreamSynchronize(st);

    check(r.open(fd, kBlob), "opened with nothing to read");
    check(r.running() && r.waiting() == 0 && r.take(0) == nullptr, "nothing queued: nothing to take");
    ok = true;
    int next = 0;
    for (int round = 0; round < 30; ++round) {   // five at a time, the second and the last of each passed over
        size_t at[5];
        for (int k = 0; k < 5; ++k) at[k] = r.queue(blob((next + k) * 7 % kBlobs));
        for (int k : {0, 2, 3}) ok = ok && same(r.take(at[k]), (next + k) * 7 % kBlobs) && r.release_after(st);
        next += 5;
        ok = ok && r.waiting() == 1;
    }
    check(ok, "blobs queued as they become known, some never taken");
    for (int k = 0; r.waiting() < (size_t) AheadReads::most_queued(); ++k) (void) r.queue(blob(k));
    check(same(r.take((size_t) next + 62), 62), "the last of a full ring");
    cudaStreamSynchronize(st);
    r.stop();
    check(!r.running() && r.take(0) == nullptr, "stopped");
    cudaStreamDestroy(st);
    close(fd);
    if (!failures) std::printf("ahead reads: ok\n");
    return failures ? 1 : 0;
}
