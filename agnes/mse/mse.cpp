// Same translation unit, so peak, FP8 and the original pack4 stay identical.
#define pack4 pack4_rtn
#include "../quant/rtn.cpp"
#undef pack4

namespace {
inline __m256d square_diff(__m128 x, __m128 y) {
    auto d = _mm256_sub_pd(_mm256_cvtps_pd(x), _mm256_cvtps_pd(y));
    return _mm256_mul_pd(d,d);
}

inline __m256d squared(__m256 x, __m256 y) {
    return _mm256_add_pd(square_diff(_mm256_castps256_ps128(x), _mm256_castps256_ps128(y)),
                         square_diff(_mm256_extractf128_ps(x,1), _mm256_extractf128_ps(y,1)));
}

inline double sum(__m256d a) {
    auto b = _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd(a,1));
    return _mm_cvtsd_f64(_mm_add_sd(b, _mm_unpackhi_pd(b,b)));
}

// Each AVX2 lane scores a scale. +4/+5/+6 move the peak from ~6 toward ~4.
constexpr int offsets[8]={0,-1,1,-2,2,4,5,6};
struct Scales {
    alignas(32) float row[127][8];
    Scales() {
        for (int k=1; k<=126; ++k)
            for (int j=0; j<8; ++j)
                row[k][j]=d4(std::clamp(k+offsets[j],1,126));
    }
};

struct Choice { unsigned scale; double sse; };

inline Choice choose(const uint16_t *p, unsigned base, float s2, double norm2) {
    static const Scales scales;
    auto s=_mm256_mul_ps(_mm256_load_ps(scales.row[base]),_mm256_set1_ps(s2));
    auto table = _mm256_setr_ps(0,.5,1,1.5,2,3,4,6);
    auto el=_mm256_setzero_pd(), eh=el;
    for (int j=0; j<16; ++j) {
        auto x=_mm256_set1_ps(bf(p[j]&32767u));
        auto v=_mm256_mul_ps(s,_mm256_permutevar8x32_ps(table,codes(x,s)));
        el=_mm256_add_pd(el,square_diff(_mm256_castps256_ps128(x),_mm256_castps256_ps128(v)));
        eh=_mm256_add_pd(eh,square_diff(_mm256_extractf128_ps(x,1),_mm256_extractf128_ps(v,1)));
    }
    alignas(32) double scores[8];
    _mm256_store_pd(scores,el);
    _mm256_store_pd(scores+4,eh);
    // Require improvement over RTN beyond the FP32 decode-order margin.
    double limit=scores[0]-4.e-6*(norm2+scores[0]);
    int best=0;
    for (int j=1; j<8; ++j) {
        if (scores[j]<limit) {
            best=j;
            limit=scores[j];
        }
    }
    return {unsigned(std::clamp(int(base)+offsets[best],1,126)),scores[best]};
}

inline void store_codes(uint8_t *q, __m256i lo, __m256i hi) {
    auto words = _mm256_permute4x64_epi64(_mm256_packs_epi32(lo,hi),0xd8);
    auto bytes = _mm_packus_epi16(_mm256_castsi256_si128(words),_mm256_extracti128_si256(words,1));
    auto pairs = _mm_maddubs_epi16(bytes, _mm_set1_epi16(0x1001));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(q), _mm_packus_epi16(pairs,pairs));
}

inline double largest(__m256 a, __m256 y) {
    auto x = _mm256_cvtps_pd(_mm256_castps256_ps128(a));
    auto z = _mm256_cvtps_pd(_mm256_extractf128_ps(a,1));
    auto d0 = _mm256_sub_pd(x, _mm256_cvtps_pd(_mm256_castps256_ps128(y)));
    auto d1 = _mm256_sub_pd(z, _mm256_cvtps_pd(_mm256_extractf128_ps(y,1)));
    auto mask = _mm256_set1_pd(-0.);
    auto d = _mm256_max_pd(_mm256_andnot_pd(mask,d0),_mm256_andnot_pd(mask,d1));
    auto m = _mm_max_pd(_mm256_castpd256_pd128(d),_mm256_extractf128_pd(d,1));
    return _mm_cvtsd_f64(_mm_max_sd(m,_mm_unpackhi_pd(m,m)));
}
}

extern "C" void pack4(const uint16_t *p, int n, float scale2, uint8_t *q,
                      uint8_t *scales, double *stats) {
    // Stay with RTN if any positive code * scale2 * level could leave normal FP32.
    if (scale2 < 0x1p-116f || scale2 > 0x1p115f)
        return pack4_rtn(p,n,scale2,q,scales,stats);
    double energy=0, error=0, worst=0;
    #pragma omp parallel for reduction(+:energy,error) reduction(max:worst)
    for (int i=0; i<n; i+=16) {
        unsigned m=0;
        for (int j=0; j<16; ++j) m=std::max(m, p[i+j]&32767u);
        if (!m) {
            scales[i/16]=0;
            std::memset(q+i/2,0,8);
            continue;
        }
        const unsigned base = std::max(1u,e4(bf(m)/(6.f*scale2)));
        auto x0=load8(p+i), x1=load8(p+i+8);
        auto a=_mm256_andnot_ps(_mm256_set1_ps(-0.f),x0);
        auto b=_mm256_andnot_ps(_mm256_set1_ps(-0.f),x1);
        auto zero=_mm256_setzero_ps();
        double norm2=sum(_mm256_add_pd(squared(a,zero),squared(b,zero)));
        Choice best=choose(p+i,base,scale2,norm2);
        scales[i/16]=best.scale;
        auto s=_mm256_set1_ps(d4(best.scale)*scale2);
        auto table=_mm256_setr_ps(0,.5,1,1.5,2,3,4,6);
        auto lo=codes(x0,s), hi=codes(x1,s);
        store_codes(q+i/2,lo,hi);
        // VPERMPS indexes with the bottom three bits, ignoring the sign bit.
        auto u=_mm256_mul_ps(_mm256_permutevar8x32_ps(table,lo),s);
        auto v=_mm256_mul_ps(_mm256_permutevar8x32_ps(table,hi),s);
        energy+=norm2;
        error+=best.sse;
        worst=std::max(worst,std::max(largest(a,u),largest(b,v)));
    }
    stats[0]=energy; stats[1]=error; stats[2]=worst;
}
