// Independent decoder for the bytes emitted by either kernel, for testing only.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <omp.h>

namespace {
double e4m3(int k) {
    return k<8 ? k/512. : std::ldexp(1+(k%8)/8.,k/8-7);
}

constexpr float levels[]={0,.5,1,1.5,2,3,4,6};
constexpr float mid[]={.25,.75,1.25,1.75,2.5,3.5,5};
}

extern "C" int verify(const uint16_t *w, int n, float s2,
                      const uint8_t *r, const uint8_t *rs, const uint8_t *q, const uint8_t *s,
                      float *orig, float *base, float *test, double *out) {
    double energy=0, se0=0, se1=0, mx0=0, mx1=0;
    int improved=0, worse=0, worse64=0, single=0, bad=0, changed=0;
    #pragma omp parallel for reduction(+:energy,se0,se1,improved,worse,worse64,single,bad,changed) reduction(max:mx0,mx1)
    for (int g=0; g<n/16; ++g) {
        if (rs[g]>126 || s[g]>126) { ++bad; continue; }
        double err[2]={}, precise[2]={}, rounded[2]={}, mx[2]={};
        for (int j=0; j<16; ++j) {
            int i=g*16+j;
            uint32_t bits=uint32_t(w[i])<<16;
            float x;
            std::memcpy(&x,&bits,4);
            orig[i]=x;
            energy+=double(x)*x;
            for (int k=0; k<2; ++k) {
                int code=(((k?q:r)[i/2])>>(4*(i%2)))&15;
                double step=e4m3((k?s:rs)[g])*s2;
                float fstep=step;
                int expected=0;
                if (fstep>0) {
                    for (int a=0; a<7; ++a) {
                        float z=fstep*mid[a];
                        expected+=std::abs(x)>z || (std::abs(x)==z && a%2);
                    }
                    if (std::signbit(x)) expected+=8;
                }
                if (expected!=code || (!step && x!=0)) ++bad;
                float value=levels[code%8]*(code>=8?-1:1);
                float y=value*fstep;
                (k?test:base)[i]=y;
                double d=double(x)-y, p=double(x)-value*step;
                err[k]+=d*d;
                precise[k]+=p*p;
                double alt=double(x)-float(value*step);
                rounded[k]+=alt*alt;
                mx[k]=std::max(mx[k],std::abs(d));
            }
        }
        improved+=err[1]<err[0];
        worse+=err[1]>err[0];
        worse64+=precise[1]>precise[0];
        single+=rounded[1]>rounded[0];
        changed+=rs[g]!=s[g];
        se0+=err[0]; se1+=err[1];
        mx0=std::max(mx0,mx[0]); mx1=std::max(mx1,mx[1]);
    }
    double vals[]={energy,se0,mx0,se1,mx1,double(improved),double(worse),double(worse64),double(changed),double(single)};
    std::copy(vals,vals+10,out);
    return bad;
}

static double dot(const float *w, const double *x, int count) {
    double sum=0;
    #pragma omp simd reduction(+:sum)
    for (int i=0; i<count; ++i) sum+=w[i]*x[i];
    return sum;
}

// Dense single-expert path. No router, shared branch, residual or activation quantization.
extern "C" void mlp(const float *gate, const float *up, const float *down,
                    int h, int d, const double *x, int batch, double *out) {
    #pragma omp parallel for
    for (int t=0; t<batch; ++t) {
        std::vector<double> z(d);
        for (int i=0; i<d; ++i) {
            double a=dot(gate+i*h,x+t*h,h);
            double b=dot(up+i*h,x+t*h,h);
            z[i]=a/(1+std::exp(-a))*b;
        }
        for (int i=0; i<h; ++i) out[t*h+i]=dot(down+i*d,z.data(),d);
    }
}
