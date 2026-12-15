/*
 * Copyright (c) 2008-2021
 *      Nakata, Maho
 *      All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 *
 */

/* MODIFIED from upstream (BSD 2-clause), 2026-12-12: vectorize independent
   updates in contiguous lower forward and backward substitution. */
#include <mpblas_dd.h>
#include "dd_simd.h"

#if DD_SIMD_HAVE_AVX2
// Four independent partial sums, in the same descending row order as the scalar loop.
__attribute__((target("avx2,fma"), optimize("fp-contract=off"),noinline))
static void backward4(long n,const dd_real *a,long lda,dd_real *x,bool nounit) {
    long end=n;
    for (; end>=4; end-=4) {
        long j=end-4;
        const dd_real *p=a+j*lda;
        __m256d h=_mm256_setr_pd(x[j].x[0],x[j+1].x[0],x[j+2].x[0],x[j+3].x[0]);
        __m256d l=_mm256_setr_pd(x[j].x[1],x[j+1].x[1],x[j+2].x[1],x[j+3].x[1]);
        for(long i=n-1;i>=end;--i) {
            const auto ah=_mm256_setr_pd(p[i].x[0],p[i+lda].x[0],p[i+2*lda].x[0],p[i+3*lda].x[0]);
            const auto al=_mm256_setr_pd(p[i].x[1],p[i+lda].x[1],p[i+2*lda].x[1],p[i+3*lda].x[1]);
            const auto xh=_mm256_set1_pd(x[i].x[0]), xl=_mm256_set1_pd(x[i].x[1]);
            const auto ph=_mm256_mul_pd(ah,xh);
            const auto err=_mm256_add_pd(_mm256_fmsub_pd(ah,xh,ph),_mm256_add_pd(_mm256_mul_pd(ah,xl),_mm256_mul_pd(al,xh)));
            const auto prod=_mm256_add_pd(ph,err), pl=_mm256_sub_pd(err,_mm256_sub_pd(prod,ph));
            const auto s=_mm256_sub_pd(h,prod), bb=_mm256_sub_pd(s,h);
            auto e=_mm256_sub_pd(_mm256_sub_pd(h,_mm256_sub_pd(s,bb)),_mm256_add_pd(prod,bb));
            e=_mm256_sub_pd(_mm256_add_pd(e,l),pl);
            h=_mm256_add_pd(s,e); l=_mm256_sub_pd(e,_mm256_sub_pd(h,s));
        }
        double hi[4],lo[4]; _mm256_storeu_pd(hi,h); _mm256_storeu_pd(lo,l);
        for(long c=end-1;c>=j;--c) {
            dd_real sum(hi[c-j],lo[c-j]);
            for(long i=end-1;i>c;--i) sum=sum-a[i+c*lda]*x[i];
            x[c]=nounit?sum/a[c+c*lda]:sum;
        }
    }
    for(long c=end-1;c>=0;--c) {
        dd_real sum=x[c];
        for(long i=n-1;i>c;--i) sum=sum-a[i+c*lda]*x[i];
        x[c]=nounit?sum/a[c+c*lda]:sum;
    }
}
#endif

void Rtrsv(const char *uplo, const char *trans, const char *diag, mplapackint const n, dd_real *a, mplapackint const lda, dd_real *x, mplapackint const incx) {
    //
    //  -- Reference BLAS level1 routine --
    //  -- Reference BLAS is a software package provided by Univ. of Tennessee,    --
    //  -- Univ. of California Berkeley, Univ. of Colorado Denver and NAG Ltd..--
    //
    //     .. Scalar Arguments ..
    //     ..
    //     .. Array Arguments ..
    //     ..
    //
    //  =====================================================================
    //
    //     .. Parameters ..
    //     ..
    //     .. Local Scalars ..
    //     ..
    //     .. External Functions ..
    //     ..
    //     .. External Subroutines ..
    //     ..
    //     .. Intrinsic Functions ..
    //     ..
    //
    //     Test the input parameters.
    //
    mplapackint info = 0;
    if (!Mlsame_dd(uplo, "U") && !Mlsame_dd(uplo, "L")) {
        info = 1;
    } else if (!Mlsame_dd(trans, "N") && !Mlsame_dd(trans, "T") && !Mlsame_dd(trans, "C")) {
        info = 2;
    } else if (!Mlsame_dd(diag, "U") && !Mlsame_dd(diag, "N")) {
        info = 3;
    } else if (n < 0) {
        info = 4;
    } else if (lda < std::max((mplapackint)1, n)) {
        info = 6;
    } else if (incx == 0) {
        info = 8;
    }
    if (info != 0) {
        Mxerbla_dd("Rtrsv ", info);
        return;
    }
    //
    //     Quick return if possible.
    //
    if (n == 0) {
        return;
    }
    //
    bool nounit = Mlsame_dd(diag, "N");
    //
    //     Set up the start point in X if the increment is not unity. This
    //     will be  ( N - 1 )*INCX  too small for descending loops.
    //
    mplapackint kx = 0;
    if (incx <= 0) {
        kx = 1 - (n - 1) * incx;
    } else if (incx != 1) {
        kx = 1;
    }
    //
    //     Start the operations. In this version the elements of A are
    //     accessed sequentially with one pass through A.
    //
    mplapackint j = 0;
    const dd_real zero = 0.0;
    dd_real temp = 0.0;
    mplapackint i = 0;
    mplapackint jx = 0;
    mplapackint ix = 0;
    if (Mlsame_dd(trans, "N")) {
        //
        //        Form  x := inv( A )*x.
        //
        if (Mlsame_dd(uplo, "U")) {
            if (incx == 1) {
                for (j = n; j >= 1; j = j - 1) {
                    if (x[j - 1] != zero) {
                        if (nounit) {
                            x[j - 1] = x[j - 1] / a[(j - 1) + (j - 1) * lda];
                        }
                        temp = x[j - 1];
                        for (i = j - 1; i >= 1; i = i - 1) {
                            x[i - 1] = x[i - 1] - temp * a[(i - 1) + (j - 1) * lda];
                        }
                    }
                }
            } else {
                jx = kx + (n - 1) * incx;
                for (j = n; j >= 1; j = j - 1) {
                    if (x[jx - 1] != zero) {
                        if (nounit) {
                            x[jx - 1] = x[jx - 1] / a[(j - 1) + (j - 1) * lda];
                        }
                        temp = x[jx - 1];
                        ix = jx;
                        for (i = j - 1; i >= 1; i = i - 1) {
                            ix = ix - incx;
                            x[ix - 1] = x[ix - 1] - temp * a[(i - 1) + (j - 1) * lda];
                        }
                    }
                    jx = jx - incx;
                }
            }
        } else {
            if (incx == 1) {
                for (j = 1; j <= n; j = j + 1) {
                    if (x[j - 1] != zero) {
                        if (nounit) {
                            x[j - 1] = x[j - 1] / a[(j - 1) + (j - 1) * lda];
                        }
                        temp = x[j - 1];
                        if (j < n)
                            dd_simd::axmy(n - j, temp, a + j + (j - 1) * lda, x + j);
                    }
                }
            } else {
                jx = kx;
                for (j = 1; j <= n; j = j + 1) {
                    if (x[jx - 1] != zero) {
                        if (nounit) {
                            x[jx - 1] = x[jx - 1] / a[(j - 1) + (j - 1) * lda];
                        }
                        temp = x[jx - 1];
                        ix = jx;
                        for (i = j + 1; i <= n; i = i + 1) {
                            ix += incx;
                            x[ix - 1] = x[ix - 1] - temp * a[(i - 1) + (j - 1) * lda];
                        }
                    }
                    jx += incx;
                }
            }
        }
    } else {
        //
        //        Form  x := inv( A**T )*x.
        //
        if (Mlsame_dd(uplo, "U")) {
            if (incx == 1) {
                for (j = 1; j <= n; j = j + 1) {
                    temp = x[j - 1];
                    for (i = 1; i <= j - 1; i = i + 1) {
                        temp = temp - a[(i - 1) + (j - 1) * lda] * x[i - 1];
                    }
                    if (nounit) {
                        temp = temp / a[(j - 1) + (j - 1) * lda];
                    }
                    x[j - 1] = temp;
                }
            } else {
                jx = kx;
                for (j = 1; j <= n; j = j + 1) {
                    temp = x[jx - 1];
                    ix = kx;
                    for (i = 1; i <= j - 1; i = i + 1) {
                        temp = temp - a[(i - 1) + (j - 1) * lda] * x[ix - 1];
                        ix += incx;
                    }
                    if (nounit) {
                        temp = temp / a[(j - 1) + (j - 1) * lda];
                    }
                    x[jx - 1] = temp;
                    jx += incx;
                }
            }
        } else {
            if (incx == 1) {
#if DD_SIMD_HAVE_AVX2
                if (n >= 64 && dd_simd::enabled()) {
                    backward4(n, a, lda, x, nounit);
                    return;
                }
#endif
                for (j = n; j >= 1; j = j - 1) {
                    temp = x[j - 1];
                    for (i = n; i >= j + 1; i = i - 1) {
                        temp = temp - a[(i - 1) + (j - 1) * lda] * x[i - 1];
                    }
                    if (nounit) {
                        temp = temp / a[(j - 1) + (j - 1) * lda];
                    }
                    x[j - 1] = temp;
                }
            } else {
                kx += (n - 1) * incx;
                jx = kx;
                for (j = n; j >= 1; j = j - 1) {
                    temp = x[jx - 1];
                    ix = kx;
                    for (i = n; i >= j + 1; i = i - 1) {
                        temp = temp - a[(i - 1) + (j - 1) * lda] * x[ix - 1];
                        ix = ix - incx;
                    }
                    if (nounit) {
                        temp = temp / a[(j - 1) + (j - 1) * lda];
                    }
                    x[jx - 1] = temp;
                    jx = jx - incx;
                }
            }
        }
    }
    //
    //     End of Rtrsv .
    //
}
