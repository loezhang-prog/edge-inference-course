#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    ggml_cpu_init();
    const auto* quant = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const auto* cpu = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    if (!cpu->vec_dot || cpu->vec_dot_type != GGML_TYPE_Q8_0) {
        std::cerr << "This checkout does not expose the Q8_0 x Q8_0 CPU dot product.\n";
        return 1;
    }
    std::cout << "shape,max_absolute_error,median_ns\n" << std::fixed << std::setprecision(6);
    for (const int size : {32, 64, 256, 1536, 4096}) {
        std::vector<float> a(size), b(size), decoded_a(size), decoded_b(size);
        const auto bytes = ggml_row_size(GGML_TYPE_Q8_0, size);
        std::vector<unsigned char> qa(bytes), qb(bytes);
        float output = 0.0f;
        double max_error = 0.0;
        for (int trial = 0; trial < 12; ++trial) {
            for (int i = 0; i < size; ++i) {
                a[i] = ((i * 13 + trial * 7) % 63 - 31) / 32.0f;
                b[i] = ((i * 19 + trial * 23) % 61 - 30) / 16.0f;
            }
            quant->from_float_ref(a.data(), qa.data(), size);
            quant->from_float_ref(b.data(), qb.data(), size);
            quant->to_float(qa.data(), decoded_a.data(), size);
            quant->to_float(qb.data(), decoded_b.data(), size);
            double reference = 0.0, magnitude = 0.0;
            for (int i = 0; i < size; ++i) {
                const auto term = static_cast<double>(decoded_a[i]) * decoded_b[i];
                reference += term;
                magnitude += std::abs(term);
            }
            cpu->vec_dot(size, &output, 0, qa.data(), 0, qb.data(), 0, 1);
            const auto error = std::abs(output - reference);
            max_error = std::max(max_error, error);
            if (!std::isfinite(output) || error > 1e-6 + 1e-5 * magnitude) {
                std::cerr << "Q8_0 output mismatch at size " << size << ", trial " << trial << '\n';
                return 1;
            }
        }

        constexpr int repeats = 10000;
        std::array<double, 5> timings{};
        double checksum = 0.0;
        for (auto& timing : timings) {
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < repeats; ++i) {
                cpu->vec_dot(size, &output, 0, qa.data(), 0, qb.data(), 0, 1);
                checksum += output;
            }
            const auto end = std::chrono::steady_clock::now();
            timing = std::chrono::duration<double, std::nano>(end - start).count() / repeats;
        }
        std::sort(timings.begin(), timings.end());
        std::cout << size << ',' << max_error << ',' << timings[2] << '\n';
        std::cerr << "shape=" << size << " checksum=" << checksum << '\n';
    }
}
