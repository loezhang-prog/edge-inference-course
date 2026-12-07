#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string_view>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

// The lab caps inputs at 16384 terms, so even all (-128) * (-128) fits in int32.
std::int32_t dot_reference(const std::int8_t* a, const std::int8_t* b, std::size_t n);
std::int32_t dot_avx2(const std::int8_t* a, const std::int8_t* b, std::size_t n);

using Dot = decltype(&dot_reference);

bool supports_avx2() {
#if defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuid(regs, 1);
    constexpr int avx_and_osxsave = (1 << 28) | (1 << 27);
    if ((regs[2] & avx_and_osxsave) != avx_and_osxsave || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2");
#endif
}

bool verify(Dot kernel, const std::vector<std::int8_t>& a, const std::vector<std::int8_t>& b) {
    const std::int8_t known_a[] = {-128, 127, 1};
    const std::int8_t known_b[] = {-128, -128, -3};
    if (kernel(known_a, known_b, 3) != 125) {
        return false;
    }

    const std::vector<std::int8_t> extremes(16384, -128);
    if (kernel(extremes.data(), extremes.data(), extremes.size()) != 268435456) {
        return false;
    }

    for (const std::size_t n : {0, 1, 15, 16, 17, 31, 32, 33, 255, 4096, 16384}) {
        for (std::size_t offset = 0; offset < 16; ++offset) {
            const auto* left = a.data() + offset;
            const auto* right = b.data() + (15 - offset);
            std::int64_t expected = 0;
            for (std::size_t i = 0; i < n; ++i) {
                expected += static_cast<std::int64_t>(left[i]) * right[i];
            }
            if (kernel(left, right, n) != expected) {
                std::cerr << "Mismatch at length " << n << ", offset " << offset << '\n';
                return false;
            }
        }
    }
    return true;
}

double measure(Dot kernel, const std::int8_t* a, const std::int8_t* b,
               std::size_t n, std::int64_t& checksum) {
    constexpr int repetitions = 20000;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repetitions; ++i) {
        checksum += kernel(a + (i % 16), b + (i % 16), n);
    }
    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::nano>(end - start).count() / repetitions;
}

int main(int argc, char** argv) {
    const bool verify_only = argc == 2 && std::string_view(argv[1]) == "--verify";
    if (argc != 1 && !verify_only) {
        std::cerr << "Usage: i8-dot [--verify]\n";
        return 1;
    }

    std::vector<std::int8_t> a(16384 + 16), b(a.size());
    std::mt19937 generator(42);
    std::uniform_int_distribution<int> dist(-128, 127);
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<std::int8_t>(dist(generator));
        b[i] = static_cast<std::int8_t>(dist(generator));
    }

    const bool avx2 = supports_avx2();
    if (!verify(dot_reference, a, b) || (avx2 && !verify(dot_avx2, a, b))) {
        std::cerr << "Correctness check failed\n";
        return 1;
    }
    std::cout << (avx2 ? "PASS: reference and AVX2\n" : "PASS: reference only (AVX2 unavailable)\n");
    if (verify_only || !avx2) {
        return 0;
    }

    std::int64_t reference_checksum = 0, avx2_checksum = 0;
    std::cout << "length,reference_ns,avx2_ns,ratio\n" << std::fixed << std::setprecision(2);
    for (const std::size_t n : {256, 4096, 16384}) {
        std::array<double, 5> reference{}, simd{};
        measure(dot_reference, a.data(), b.data(), n, reference_checksum);
        measure(dot_avx2, a.data(), b.data(), n, avx2_checksum);
        for (std::size_t run = 0; run < reference.size(); ++run) {
            if (run % 2 == 0) {
                reference[run] = measure(dot_reference, a.data(), b.data(), n, reference_checksum);
                simd[run] = measure(dot_avx2, a.data(), b.data(), n, avx2_checksum);
            } else {
                simd[run] = measure(dot_avx2, a.data(), b.data(), n, avx2_checksum);
                reference[run] = measure(dot_reference, a.data(), b.data(), n, reference_checksum);
            }
        }
        std::sort(reference.begin(), reference.end());
        std::sort(simd.begin(), simd.end());
        std::cout << n << ',' << reference[2] << ',' << simd[2] << ',' << reference[2] / simd[2] << '\n';
    }
    if (reference_checksum != avx2_checksum) {
        std::cerr << "Benchmark checksums differ\n";
        return 1;
    }
    std::cout << "checksum=" << reference_checksum << '\n';
}
