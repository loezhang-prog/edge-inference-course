#include <cstddef>
#include <cstdint>

std::int32_t dot_reference(const std::int8_t* a, const std::int8_t* b, std::size_t n) {
    std::int32_t sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        sum += static_cast<std::int32_t>(a[i]) * b[i];
    }
    return sum;
}
