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
/* Optional CUDA support for the blocked Cholesky factorization (Rpotrf, lower case).

   The device keeps an n x n column-major copy of the matrix (leading dimension n).  Each
   block step of Rpotrf hands the GPU a set of rows of the trailing update

        C(r, c) += T(c, l) * A(r, l)      for l = 0, 1, ..., k-1 with mask(c, l) != 0

   where T(c, l) = alpha * B(c, l) is computed on the host, exactly as Rgemm_NT_omp computes
   its "temp".  Each GPU thread owns a few elements of C and runs the same sequence of
   binary64 operations, in the same order of l, as dd_simd::axpy does for that element, so
   the rows computed on the GPU equal the rows computed on the CPU.

   Everything is queued on one CUDA stream.  The host buffers used for the transfers are
   pinned and owned by this module.  The interface uses plain doubles (a dd_real is two
   consecutive doubles), so this header and dd_gpu.cu do not need the QD headers. */
#ifndef DD_GPU_H
#define DD_GPU_H

namespace dd_gpu {

// True when a CUDA device can be used and SDPA_GPU is not "0".  The first call picks the
// device (SDPA_GPU_DEVICE, default 0).
bool available();

// True while no CUDA error has occurred.  After an error the GPU is not used again.
bool usable();

// Name of the device in use, or an empty string.
const char *device_name();

// Device and pinned host space for an n x n matrix and block size nb.  Returns false when
// it does not fit; the caller then uses the CPU only.
bool reserve(long n, long nb);

// Host buffers for T (jb x k dd values, leading dimension jb) and mask (jb x k bytes).
double *t_buffer();
unsigned char *mask_buffer();

// Queue: mark the start of a timed GPU step.
void begin();

// Queue: copy rows [r0, r1) of columns [c0, c0 + nc) of the host matrix (leading dimension
// lda) to the same place on the device.  which = 0 for the block to update, 1 for a
// finished panel; the two use different host buffers.
void upload(const double *host, long lda, long r0, long r1, long c0, long nc, int which);

// Queue: the trailing update above for rows [r0, r0 + g) and columns [c0, c0 + jb), with
// A(r, l) = device(r, l), using T and mask from t_buffer() and mask_buffer().
void gemm_nt(long r0, long g, long c0, int jb, long k);

// Queue: copy rows [r0, r1) of columns [c0, c0 + nc) from the device back to the host.
void download(long r0, long r1, long c0, long nc);

// Wait for the queued step, copy the downloaded rows into host (leading dimension lda) and
// return the GPU time of the step in seconds through *seconds.  Returns false after a CUDA
// error; the host rows are then left untouched.
bool finish(double *host, long lda, double *seconds);

// Wait until everything queued has finished.
void sync();

}  // namespace dd_gpu

#endif
