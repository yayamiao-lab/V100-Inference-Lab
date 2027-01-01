// BF16 little endian, E4M3FN and E2M1, round to nearest even.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>

static float bf(unsigned x) {
    uint32_t u = x << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static unsigned e4(float x) {  // nonnegative, saturating
    if (x >= 448.f) return 126;
    if (x < 0.015625f) return unsigned(std::nearbyint(x * 512.f));
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    bits += 0x7ffff + ((bits >> 20) & 1);
    return (bits >> 20) - 960;
}

static float d4(unsigned x) {
    return x < 8 ? x / 512.f : bf((x + 960) << 4);
}

extern "C" void threads(int n) { omp_set_num_threads(n); }

// Finite BF16 magnitudes have monotonically ordered integer representations.
extern "C" float peak(const uint16_t *p, int n) {
    int m = 0;
    #pragma omp parallel for simd reduction(max:m)
    for (int i=0; i<n; ++i) m = std::max(m, p[i] & 32767);
    return m >= 0x7f80 ? -1.f : bf(m);
}

static uint8_t lut[65536];
static float decoded[256];

extern "C" void setup8(float scale) {
    for (int i=0; i<32768; ++i) {
        unsigned q = i >= 0x7f80 ? 127 : e4(bf(i) / scale);
        lut[i] = q;
        lut[i+32768] = q | 128;
    }
    for (int i=0; i<128; ++i) {
        decoded[i] = d4(i) * scale;
        decoded[i+128] = -decoded[i];
    }
}

extern "C" void pack8(const uint16_t *p, int n, uint8_t *q, double *stats) {
    double energy=0, error=0, worst=0;
    #pragma omp parallel for reduction(+:energy,error) reduction(max:worst)
    for (int i=0; i<n; ++i) {
        q[i] = lut[p[i]];
        double x = bf(p[i]), diff = x - decoded[q[i]];
        energy += x*x;
        error += diff*diff;
        worst = std::max(worst, std::abs(diff));
    }
    stats[0]=energy; stats[1]=error; stats[2]=worst;
}

// Compare at exact midpoints times the scale. Use >= when the upper code is even.
static __m256i codes(__m256 x, __m256 s) {
    const __m256 a = _mm256_andnot_ps(_mm256_set1_ps(-0.f), x);
    __m256i q = _mm256_slli_epi32(_mm256_srli_epi32(_mm256_castps_si256(x),31),3);
    #define STEP(v,cmp) q = _mm256_sub_epi32(q, _mm256_castps_si256( \
        _mm256_cmp_ps(a, _mm256_mul_ps(s, _mm256_set1_ps(v)), cmp)))
    STEP(.25f,_CMP_GT_OQ);
    STEP(.75f,_CMP_GE_OQ);
    STEP(1.25f,_CMP_GT_OQ);
    STEP(1.75f,_CMP_GE_OQ);
    STEP(2.5f,_CMP_GT_OQ);
    STEP(3.5f,_CMP_GE_OQ);
    STEP(5.f,_CMP_GT_OQ);
    #undef STEP
    return q;
}

static __m256 load8(const uint16_t *p) {
    auto u = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u),16));
}

extern "C" void pack4(const uint16_t *p, int n, float scale2, uint8_t *q,
                      uint8_t *scales, double *stats) {
    const float levels[16] = {0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6};
    double energy=0, error=0, worst=0;
    #pragma omp parallel for reduction(+:energy,error) reduction(max:worst)
    for (int i=0; i<n; i+=16) {
        unsigned m=0;
        for (int j=0; j<16; ++j) m=std::max(m, p[i+j]&32767u);
        unsigned code = e4(bf(m) / (6.f*scale2));
        if (m && !code) code=1;
        scales[i/16]=code;
        if (!m) {
            std::memset(q+i/2,0,8);
            continue;
        }
        float s=d4(code)*scale2;
        alignas(32) int tmp[16];
        for (int j : {0,8}) {
            auto vals = codes(load8(p+i+j), _mm256_set1_ps(s));
            _mm256_store_si256(reinterpret_cast<__m256i*>(tmp+j), vals);
        }
        for (int j=0; j<16; j+=2) q[(i+j)/2]=tmp[j] | (tmp[j+1]<<4);
        for (int j=0; j<16; ++j) {
            double x=bf(p[i+j]), diff=x-levels[tmp[j]]*s;
            energy+=x*x;
            error+=diff*diff;
            worst=std::max(worst,std::abs(diff));
        }
    }
    stats[0]=energy; stats[1]=error; stats[2]=worst;
}
