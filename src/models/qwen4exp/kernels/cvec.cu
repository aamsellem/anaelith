// src/models/qwen4exp/kernels/cvec.cu - see include/basalt/models/qwen4exp/kernels/cvec.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"

#include <cuda_runtime.h>

#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int MAXK = 16;   // n_embd up to 4096, held in registers between the dot and the update

Cvec g_cvec;                 // the description; its device pointers are the uploading device's
bool g_on_host = false;
// the tables on every device that holds them (a layer split applies the vector on several)
constexpr int kDevices = 64;
constexpr int kMaxRows = 1024;   // a window's rows (kVerifyMaxT is 256)
struct DevTables {
    float* dir = nullptr; float* s = nullptr; int* on = nullptr;
    float* dir2 = nullptr; float* s2 = nullptr;   // the second direction (project mode), when a file has one
    int* rows = nullptr;                          // per window row: the row's request steers (cvec_set_rows)
    int* pf = nullptr;                            // the prompt read's request steers (cvec_set_prompt)
};
DevTables g_dev[kDevices];
std::vector<float> g_dir_host, g_s_host, g_dir2_host, g_s2_host;
bool g_pf_host = true;
void free_tables(DevTables& t) {
    for (void* p : {(void*) t.dir, (void*) t.s, (void*) t.on, (void*) t.dir2, (void*) t.s2, (void*) t.rows, (void*) t.pf})
        if (p != nullptr) cudaFree(p);
    t = DevTables{};
}
int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}
bool upload_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (t.dir != nullptr) return true;
    const int flag = g_on_host ? 1 : 0, pf = g_pf_host ? 1 : 0;
    const std::vector<int> rows((size_t) kMaxRows, flag);
    const bool two = !g_dir2_host.empty();
    if (cudaMalloc(&t.dir, g_dir_host.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&t.s, g_s_host.size() * sizeof(float)) != cudaSuccess || cudaMalloc(&t.on, sizeof(int)) != cudaSuccess ||
        cudaMalloc(&t.rows, (size_t) kMaxRows * sizeof(int)) != cudaSuccess || cudaMalloc(&t.pf, sizeof(int)) != cudaSuccess ||
        (two && (cudaMalloc(&t.dir2, g_dir2_host.size() * sizeof(float)) != cudaSuccess ||
                 cudaMalloc(&t.s2, g_s2_host.size() * sizeof(float)) != cudaSuccess)) ||
        basalt::core::device_copy(t.dir, g_dir_host.data(), g_dir_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        basalt::core::device_copy(t.s, g_s_host.data(), g_s_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        basalt::core::device_copy(t.on, &flag, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
        basalt::core::device_copy(t.pf, &pf, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
        basalt::core::device_copy(t.rows, rows.data(), rows.size() * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
        (two && (basalt::core::device_copy(t.dir2, g_dir2_host.data(), g_dir2_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                 basalt::core::device_copy(t.s2, g_s2_host.data(), g_s2_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess))) {
        free_tables(t);
        err = "control vector: device allocation failed";
        return false;
    }
    return true;
}

// the fused hyper-connection read's gate (fused_gr.cu), so a write done here is bitwise the one it would have folded
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

// one block per (token, stream): the pending write, then h . v over the stream, then the update.  The tokens ride the
// grid's x, whose limit is 2^31 - 1: grid y stops at 65535, a prompt chunk of 65536 rows and more.
__global__ void cvec_kernel(float* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l,
                            const float* __restrict__ dir2, const float* __restrict__ s2_l,
                            const int* __restrict__ on, int per_row, int mode, int64_t layer, int n, int hc, int64_t r_ld,
                            const float* __restrict__ bo, int64_t bo_ld, const float* __restrict__ inj,
                            int64_t inj_ld, int write) {
    const int64_t t = blockIdx.x;
    const int c = blockIdx.y;
    float* r = R + t * r_ld + (int64_t) c * n;
    const float s = s_l[layer];
    const bool steer = on[per_row ? t : 0] != 0 && s != 0.0f;   // uniform over the block
    if (!steer && !write) return;
    const float* v = dir + layer * n;
    const float s2 = (dir2 != nullptr && mode == 0) ? s2_l[layer] : 0.0f;
    const float* v2 = s2 != 0.0f ? dir2 + layer * n : nullptr;
    float dot2 = 0.0f;
    const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
    const float* b = write ? bo + t * bo_ld : nullptr;
    float x[MAXK];
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = r[d];
            if (write) xv = fmaf(b[d], w, xv);
            x[k] = xv;
            if (steer && mode == 0) dot = fmaf(xv, v[d], dot);
            if (steer && v2 != nullptr) dot2 = fmaf(xv, v2[d], dot2);
        }
    }
    if (steer && mode == 0) {
        __shared__ float part[THREADS / 32], part2[THREADS / 32];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, o);
            dot2 += __shfl_xor_sync(0xffffffffu, dot2, o);
        }
        if ((threadIdx.x & 31) == 0) { part[threadIdx.x >> 5] = dot; part2[threadIdx.x >> 5] = dot2; }
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < THREADS / 32 ? part[threadIdx.x] : 0.0f;
            float p2 = threadIdx.x < THREADS / 32 ? part2[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                p += __shfl_xor_sync(0xffffffffu, p, o);
                p2 += __shfl_xor_sync(0xffffffffu, p2, o);
            }
            if (threadIdx.x == 0) { part[0] = p; part2[0] = p2; }
        }
        __syncthreads();
        dot = part[0] * s;      // s (h . v)
        dot2 = part2[0] * s2;   // s2 (h . v2), 0 without a second direction
    }
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = x[k];
            if (steer) xv = mode == 0 ? fmaf(-dot, v[d], xv) : xv + v[d];
            if (steer && v2 != nullptr) xv = fmaf(-dot2, v2[d], xv);
            r[d] = xv;
        }
    }
}

}  // namespace

const Cvec& cvec() { return g_cvec; }

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err) {
    return cvec_upload2(dir, s, {}, {}, mode, first, last, n_embd, hc, err);
}

bool cvec_upload2(const std::vector<float>& dir, const std::vector<float>& s, const std::vector<float>& dir2,
                  const std::vector<float>& s2, int mode, int first, int last, int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1 || n_embd > (int64_t) THREADS * MAXK) { err = "control vector: unsupported n_embd"; return false; }
    if (s.empty() || dir.size() != s.size() * (size_t) n_embd) { err = "control vector: bad table sizes"; return false; }
    if (!dir2.empty() && (mode != 0 || dir2.size() != dir.size() || s2.size() != s.size())) {
        err = "control vector: a second direction needs --cvec-mode project and the first table's sizes";
        return false;
    }
    int prev = 0;   // a new vector replaces the old one on every device
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].dir == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        free_tables(g_dev[d]);
    }
    cudaSetDevice(prev);
    g_cvec = Cvec{};
    g_dir_host = dir;
    g_s_host = s;
    g_dir2_host = dir2;
    g_s2_host = s2;
    g_on_host = true;
    g_pf_host = true;
    if (!upload_here(err)) {
        g_dir_host.clear();
        g_s_host.clear();
        g_dir2_host.clear();
        g_s2_host.clear();
        g_on_host = false;
        return false;
    }
    const DevTables& t = g_dev[cur_device()];
    g_cvec.dir = t.dir;
    g_cvec.s = t.s;
    g_cvec.on = t.on;
    g_cvec.dir2 = t.dir2;
    g_cvec.s2 = t.s2;
    g_cvec.mode = mode;
    g_cvec.first = first;
    g_cvec.last = last;
    g_cvec.n_embd = n_embd;
    g_cvec.hc = hc;
    g_cvec.steered.assign(s.size(), false);
    for (size_t l = 0; l < s.size(); ++l) g_cvec.steered[l] = s[l] != 0.0f || (!s2.empty() && s2[l] != 0.0f);
    return true;
}

bool cvec_replicate(std::string& err) { return !g_cvec.loaded() || upload_here(err); }

void cvec_set_enabled(bool on) {
    if (!g_cvec.loaded() || on == g_on_host) return;
    int prev = 0;
    cudaGetDevice(&prev);
    const int v = on ? 1 : 0;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].on == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();   // nothing in flight may still read the flag
        basalt::core::device_copy(g_dev[d].on, &v, sizeof(int), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
    g_on_host = on;
}

bool cvec_enabled() { return g_cvec.loaded() && g_on_host; }

int cvec_max_rows() { return kMaxRows; }

void cvec_set_rows(const int* rows, int n, void* stream) {
    if (!g_cvec.loaded() || n < 1) return;
    if (n > kMaxRows) n = kMaxRows;
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].rows == nullptr) continue;
        if (d == prev && stream != nullptr) {   // pageable source: staged at once, the copy ordered on the stream
            cudaMemcpyAsync(g_dev[d].rows, rows, (size_t) n * sizeof(int), cudaMemcpyHostToDevice, (cudaStream_t) stream);
            continue;
        }
        cudaSetDevice(d);
        basalt::core::device_copy(g_dev[d].rows, rows, (size_t) n * sizeof(int), cudaMemcpyHostToDevice);
        cudaSetDevice(prev);
    }
    cudaSetDevice(prev);
}

void cvec_set_prompt(bool on) {
    if (!g_cvec.loaded() || on == g_pf_host) return;
    int prev = 0;
    cudaGetDevice(&prev);
    const int v = on ? 1 : 0;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].pf == nullptr) continue;
        cudaSetDevice(d);
        basalt::core::device_copy(g_dev[d].pf, &v, sizeof(int), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
    g_pf_host = on;
}

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream, CvecSwitch sw) {
    if (!g_cvec.loaded() || T < 1) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    if (sw == CvecSwitch::rows && T > kMaxRows) throw std::runtime_error("cvec_apply: a window of more rows than the row switches");
    const int* flag = sw == CvecSwitch::rows ? t.rows : sw == CvecSwitch::prompt ? t.pf : t.on;
    const dim3 grid((unsigned) T, (unsigned) g_cvec.hc);
    cvec_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(R, t.dir, t.s, t.dir2, t.s2, flag,
                                                            sw == CvecSwitch::rows ? 1 : 0, g_cvec.mode, layer,
                                                            (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, bo, bo_ld,
                                                            inj, inj_ld, write ? 1 : 0);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("cvec_apply: launch failed");
}

}  // namespace basalt::kernels
