// SPDX-License-Identifier: GPL-3.0-or-later
/* Distributed under the GNU General Public License version 3 or later; see LICENSE. */
/* NEW FILE (GPLv3 or later), 2026-12-12: check backward substitution against the scalar reference. */
// Compare both words of the DD triangular solve against the scalar operation order.
#include <mpblas_dd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Real = dd_real;
static Real sample(long i) {
    if(i%11==0) return Real(-0.0);
    if(i%7==0) return Real(0);
    return Real((int)(i%19)-9)/Real((int)(i%5)+37);
}
int main() {
  size_t elements=0; int cases=0;
  for(long n:{1,3,4,5,31,63,64,65,66,67,68,95,96,129,257,763})
    for(bool unit:{false,true}) for(long stride:{1,2,-1}) for(long pad:{0,3}){
        long lda=n+pad, step=std::abs(stride), offset=stride<0?(n-1)*step:0;
        std::vector<Real>a(n*lda),x(n*step+4);
        for(size_t i=0;i<a.size();++i)a[i]=sample(i+9)/Real(8);
        for(long j=0;j<n;++j)a[j+j*lda]=unit?Real(0):Real(2)+sample(j);
        for(size_t i=0;i<x.size();++i)x[i]=sample(i+1);
        auto ref=x;
        for(long j=n-1;j>=0;--j) {
            Real t=ref[offset+j*stride];
            for(long i=n-1;i>j;--i)t=t-a[i+j*lda]*ref[offset+i*stride];
            ref[offset+j*stride]=unit?t:t/a[j+j*lda];
        }
        Rtrsv("L","T",unit?"U":"N",n,a.data(),lda,x.data(),stride);
        if(std::memcmp(x.data(),ref.data(),x.size()*sizeof(Real))) {
            std::fprintf(stderr,"mismatch %ld %d %ld %ld\n",n,unit,stride,pad);return 1;
        }
        elements+=x.size();++cases;
    }
  std::printf("%d backward cases, %zu elements exact\n",cases,elements);
}
