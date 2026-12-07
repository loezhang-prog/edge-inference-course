#include <cstddef>
#include <cstdint>
#include <immintrin.h>

std::int32_t dot_reference(const std::int8_t* a, const std::int8_t* b, std::size_t n);

std::int32_t dot_avx2(const std::int8_t* a, const std::int8_t* b, std::size_t n) {
    __m256i sums = _mm256_setzero_si256();
    std::size_t i = 0;
    for (; n - i >= 16; i += 16) {
        const auto a8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const auto b8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const auto a16 = _mm256_cvtepi8_epi16(a8);
        const auto b16 = _mm256_cvtepi8_epi16(b8);
        // Multiply adjacent pairs and accumulate their exact int32 sums.
        sums = _mm256_add_epi32(sums, _mm256_madd_epi16(a16, b16));
    }

    alignas(32) std::int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sums);
    auto result = dot_reference(a + i, b + i, n - i);
    for (const auto lane : lanes) {
        result += lane;
    }
    return result;
}
