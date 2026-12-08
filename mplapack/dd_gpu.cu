/* -------------------------------------------------------------

This file is part of sdpa-dd-omp-simd-cuda.
Copyright (C) 2026 Mattia Sabatini

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

------------------------------------------------------------- */
/* NEW FILE (GPLv3 or later), 2026-12-06, sdpa-dd-omp-simd-cuda: no upstream file corresponds to it. */
/* CUDA part of the optional GPU support; see dd_gpu.h.

   The device arithmetic uses only the intrinsics __dmul_rn, __dadd_rn, __dsub_rn and
   __fma_rn, which the compiler never contracts or reorders, and the file is also compiled
   with -fmad=false.  The single fused operation is the one dd_simd::axpy also uses: the
   exact error of the product of the two high words. */
#include "dd_gpu.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

struct State {
    int status = -1;  // -1 not checked yet, 0 not usable, 1 usable
    int sms = 0;
    char name[256] = "";
    long n = 0, nb = 0;
    double *D = nullptr;       // device matrix, n x n dd values, leading dimension n
    double *dT = nullptr;      // device T, nb x n dd values
    unsigned char *dM = nullptr;
    double *hBlock = nullptr;  // pinned: block to update (upload, then download)
    double *hPanel = nullptr;  // pinned: finished panel
    double *hT = nullptr;      // pinned: T
    unsigned char *hM = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr, panelDone = nullptr;
    bool panelPending = false;
    // download waiting for finish()
    long dlRows = 0, dlR0 = 0, dlC0 = 0, dlNc = 0;
};

State st;

bool ok(cudaError_t e, const char *what) {
    if (e == cudaSuccess)
        return true;
    if (st.status == 1)
        std::fprintf(stderr, "sdpa_dd: CUDA error in %s (%s); the GPU is not used any more\n", what, cudaGetErrorString(e));
    st.status = 0;
    return false;
}

void release() {
    if (st.D) cudaFree(st.D);
    if (st.dT) cudaFree(st.dT);
    if (st.dM) cudaFree(st.dM);
    if (st.hBlock) cudaFreeHost(st.hBlock);
    if (st.hPanel) cudaFreeHost(st.hPanel);
    if (st.hT) cudaFreeHost(st.hT);
    if (st.hM) cudaFreeHost(st.hM);
    st.D = st.dT = st.hBlock = st.hPanel = st.hT = nullptr;
    st.dM = st.hM = nullptr;
    st.n = st.nb = 0;
}

/* C += T * A for one element, in dd arithmetic.  Line by line the same binary64 operations
   as dd_simd::axpy_avx2 (and QD's sloppy dd_real * and += under this project's
   configuration):  P = T * A, then C = C + P. */
__device__ __forceinline__ void dd_madd(double th, double tl, double ah, double al, double &ch, double &cl) {
    double p1 = __dmul_rn(th, ah);
    double p2 = __fma_rn(th, ah, -p1);                                  // exact error of th*ah
    const double cross = __dadd_rn(__dmul_rn(th, al), __dmul_rn(tl, ah));
    p2 = __dadd_rn(p2, cross);
    const double s = __dadd_rn(p1, p2);                                 // quick_two_sum
    p2 = __dsub_rn(p2, __dsub_rn(s, p1));
    p1 = s;
    const double s1 = __dadd_rn(ch, p1);                                // two_sum(c0, p1)
    const double bb = __dsub_rn(s1, ch);
    double e = __dadd_rn(__dsub_rn(ch, __dsub_rn(s1, bb)), __dsub_rn(p1, bb));
    e = __dadd_rn(e, cl);                                               // e += c1
    e = __dadd_rn(e, p2);                                               // e += p2
    const double rh = __dadd_rn(s1, e);                                 // quick_two_sum
    cl = __dsub_rn(e, __dsub_rn(rh, s1));
    ch = rh;
}

constexpr int kRows = 128;   // threads per block, one row each
constexpr int kChunk = 32;   // values of l staged in shared memory at a time

/* One thread per row r of [0, g), NC consecutive columns per block.  Each element keeps its
   own sequence l = 0, 1, ..., k-1, as on the CPU; the threads only differ in which elements
   they own. */
template <int NC>
__global__ void gemm_nt_kernel(double *D, long n, long r0, long g, long c0, int jb, long k, const double *T, const unsigned char *M) {
    __shared__ double sT[kChunk][NC][2];
    __shared__ unsigned char sM[kChunk][NC];
    const long r = (long)blockIdx.x * kRows + threadIdx.x;
    const int cb = blockIdx.y * NC;
    const bool active = r < g;
    double ch[NC], cl[NC];
    double *C = D + 2 * ((r0 + r) + (c0 + cb) * n);
    const double *A = D + 2 * (r0 + r);
#pragma unroll
    for (int c = 0; c < NC; c++) {
        ch[c] = 0.0;
        cl[c] = 0.0;
        if (active && cb + c < jb) {
            ch[c] = C[2 * c * n];
            cl[c] = C[2 * c * n + 1];
        }
    }
    for (long l0 = 0; l0 < k; l0 += kChunk) {
        const int cnt = (k - l0) < kChunk ? (int)(k - l0) : kChunk;
        __syncthreads();
        for (int t = threadIdx.x; t < kChunk * NC; t += kRows) {
            const int ll = t / NC, c = t % NC;
            if (ll < cnt && cb + c < jb) {
                const long idx = (cb + c) + (l0 + ll) * (long)jb;
                sT[ll][c][0] = T[2 * idx];
                sT[ll][c][1] = T[2 * idx + 1];
                sM[ll][c] = M[idx];
            } else {
                sM[ll][c] = 0;
            }
        }
        __syncthreads();
        if (active) {
            for (int ll = 0; ll < cnt; ll++) {
                const double *a = A + 2 * (l0 + ll) * n;
                const double ah = a[0], al = a[1];
#pragma unroll
                for (int c = 0; c < NC; c++)
                    if (sM[ll][c])
                        dd_madd(sT[ll][c][0], sT[ll][c][1], ah, al, ch[c], cl[c]);
            }
        }
    }
    if (active) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            if (cb + c < jb) {
                C[2 * c * n] = ch[c];
                C[2 * c * n + 1] = cl[c];
            }
        }
    }
}

template <int NC>
void launch(long r0, long g, long c0, int jb, long k) {
    dim3 grid((unsigned)((g + kRows - 1) / kRows), (unsigned)((jb + NC - 1) / NC));
    gemm_nt_kernel<NC><<<grid, kRows, 0, st.stream>>>(st.D, st.n, r0, g, c0, jb, k, st.dT, st.dM);
}

// Pack rows [r0, r1) of columns [c0, c0 + nc) of a column-major dd matrix into buf.
void pack(double *buf, const double *host, long lda, long r0, long r1, long c0, long nc) {
    const long rows = r1 - r0;
#pragma omp parallel for schedule(static)
    for (long c = 0; c < nc; c++)
        std::memcpy(buf + 2 * c * rows, host + 2 * (r0 + (c0 + c) * lda), 16 * rows);
}

void unpack(double *host, long lda, const double *buf, long r0, long r1, long c0, long nc) {
    const long rows = r1 - r0;
#pragma omp parallel for schedule(static)
    for (long c = 0; c < nc; c++)
        std::memcpy(host + 2 * (r0 + (c0 + c) * lda), buf + 2 * c * rows, 16 * rows);
}

}  // namespace

namespace dd_gpu {

bool available() {
    if (st.status >= 0)
        return st.status == 1;
    st.status = 0;
    const char *e = std::getenv("SDPA_GPU");
    if (e != nullptr && e[0] == '0')
        return false;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        cudaGetLastError();
        return false;
    }
    int dev = 0;
    const char *d = std::getenv("SDPA_GPU_DEVICE");
    if (d != nullptr)
        dev = std::atoi(d);
    if (dev < 0 || dev >= count)
        dev = 0;
    cudaDeviceProp p;
    if (cudaSetDevice(dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    std::snprintf(st.name, sizeof st.name, "%s", p.name);
    st.sms = p.multiProcessorCount;
    if (cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&st.start) != cudaSuccess || cudaEventCreate(&st.stop) != cudaSuccess ||
        cudaEventCreateWithFlags(&st.panelDone, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    st.status = 1;
    return true;
}

bool usable() { return st.status == 1; }

const char *device_name() { return st.name; }

bool reserve(long n, long nb) {
    if (!available())
        return false;
    if (n <= st.n && nb <= st.nb)
        return true;
    sync();
    release();
    const size_t dd = 2 * sizeof(double);
    bool good = cudaMalloc(&st.D, dd * n * n) == cudaSuccess &&
                cudaMalloc(&st.dT, dd * nb * n) == cudaSuccess &&
                cudaMalloc(&st.dM, (size_t)nb * n) == cudaSuccess &&
                cudaMallocHost(&st.hBlock, dd * n * nb) == cudaSuccess &&
                cudaMallocHost(&st.hPanel, dd * n * nb) == cudaSuccess &&
                cudaMallocHost(&st.hT, dd * nb * n) == cudaSuccess &&
                cudaMallocHost(&st.hM, (size_t)nb * n) == cudaSuccess;
    if (!good) {
        cudaGetLastError();  // an allocation failure is not sticky; smaller sizes may still fit
        release();
        return false;
    }
    st.n = n;
    st.nb = nb;
    // Load every kernel once (CUDA loads them lazily, at the first launch), so that this
    // cost does not enter the first measured step.  One row, no inner terms: the element
    // is read and written back unchanged.
    launch<8>(0, 1, 0, 1, 0);
    launch<4>(0, 1, 0, 1, 0);
    launch<2>(0, 1, 0, 1, 0);
    launch<1>(0, 1, 0, 1, 0);
    if (!ok(cudaGetLastError(), "kernel launch") || !ok(cudaStreamSynchronize(st.stream), "cudaStreamSynchronize"))
        return false;
    return true;
}

double *t_buffer() { return st.hT; }
unsigned char *mask_buffer() { return st.hM; }

void begin() {
    if (usable())
        ok(cudaEventRecord(st.start, st.stream), "cudaEventRecord");
}

void upload(const double *host, long lda, long r0, long r1, long c0, long nc, int which) {
    if (!usable() || r1 <= r0 || nc <= 0)
        return;
    double *buf = which == 0 ? st.hBlock : st.hPanel;
    if (which == 1 && st.panelPending) {
        // the previous panel upload must have left the buffer before it is reused
        if (!ok(cudaEventSynchronize(st.panelDone), "cudaEventSynchronize"))
            return;
        st.panelPending = false;
    }
    pack(buf, host, lda, r0, r1, c0, nc);
    const size_t width = 16 * (size_t)(r1 - r0);
    if (!ok(cudaMemcpy2DAsync(st.D + 2 * (r0 + c0 * st.n), 16 * st.n, buf, width, width, nc, cudaMemcpyHostToDevice, st.stream), "upload"))
        return;
    if (which == 1) {
        if (ok(cudaEventRecord(st.panelDone, st.stream), "cudaEventRecord"))
            st.panelPending = true;
    }
}

void gemm_nt(long r0, long g, long c0, int jb, long k) {
    if (!usable() || g <= 0 || jb <= 0)
        return;
    if (!ok(cudaMemcpyAsync(st.dT, st.hT, 16 * (size_t)jb * k, cudaMemcpyHostToDevice, st.stream), "upload T") ||
        !ok(cudaMemcpyAsync(st.dM, st.hM, (size_t)jb * k, cudaMemcpyHostToDevice, st.stream), "upload mask"))
        return;
    // Enough blocks to fill the device: fewer columns per block on large GPUs.
    const long rowBlocks = (g + kRows - 1) / kRows;
    const long want = 4L * st.sms;
    if (rowBlocks * ((jb + 7) / 8) >= want)
        launch<8>(r0, g, c0, jb, k);
    else if (rowBlocks * ((jb + 3) / 4) >= want)
        launch<4>(r0, g, c0, jb, k);
    else if (rowBlocks * ((jb + 1) / 2) >= want)
        launch<2>(r0, g, c0, jb, k);
    else
        launch<1>(r0, g, c0, jb, k);
    ok(cudaGetLastError(), "kernel launch");
}

void download(long r0, long r1, long c0, long nc) {
    if (!usable() || r1 <= r0 || nc <= 0)
        return;
    const size_t width = 16 * (size_t)(r1 - r0);
    if (!ok(cudaMemcpy2DAsync(st.hBlock, width, st.D + 2 * (r0 + c0 * st.n), 16 * st.n, width, nc, cudaMemcpyDeviceToHost, st.stream), "download"))
        return;
    st.dlRows = r1 - r0;
    st.dlR0 = r0;
    st.dlC0 = c0;
    st.dlNc = nc;
}

bool finish(double *host, long lda, double *seconds) {
    if (!usable())
        return false;
    if (!ok(cudaEventRecord(st.stop, st.stream), "cudaEventRecord") ||
        !ok(cudaEventSynchronize(st.stop), "cudaEventSynchronize"))
        return false;
    // the whole stream up to here has finished, the panel upload included
    st.panelPending = false;
    float ms = 0.0f;
    if (!ok(cudaEventElapsedTime(&ms, st.start, st.stop), "cudaEventElapsedTime"))
        return false;
    if (seconds != nullptr)
        *seconds = 1e-3 * ms;
    if (st.dlRows > 0)
        unpack(host, lda, st.hBlock, st.dlR0, st.dlR0 + st.dlRows, st.dlC0, st.dlNc);
    st.dlRows = 0;
    return true;
}

void sync() {
    if (st.stream != nullptr && st.status == 1)
        ok(cudaStreamSynchronize(st.stream), "cudaStreamSynchronize");
    st.panelPending = false;
}

}  // namespace dd_gpu
