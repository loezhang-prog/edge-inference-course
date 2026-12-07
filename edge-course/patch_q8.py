"""Preview or apply an experimental Q8_0 CPU kernel in a dedicated checkout."""

import argparse
import difflib
from pathlib import Path


KERNEL = r"""
    /* edge-course Q8 experiment: widen signed bytes before multiplication. */
#if ENABLE_EXPERIMENT
    if (nrc == 1 && n % QK8_0 == 0) {
        const block_q8_0 * left = vx;
        const block_q8_0 * right = vy;
        float total = 0.0f;
        for (int block = 0; block < n / QK8_0; ++block) {
            int32_t dot = 0;
            SIMD_BODY
            const float scale = GGML_CPU_FP16_TO_FP32(left[block].d) *
                                GGML_CPU_FP16_TO_FP32(right[block].d);
            total += scale * dot;
        }
        *s = total;
        return;
    }
#endif
"""

AVX2 = r"""__m256i sums = _mm256_setzero_si256();
            for (int offset = 0; offset < QK8_0; offset += 16) {
                const __m128i a = _mm_loadu_si128((const __m128i *)(left[block].qs + offset));
                const __m128i b = _mm_loadu_si128((const __m128i *)(right[block].qs + offset));
                sums = _mm256_add_epi32(sums,
                    _mm256_madd_epi16(_mm256_cvtepi8_epi16(a), _mm256_cvtepi8_epi16(b)));
            }
            int32_t lanes[8];
            _mm256_storeu_si256((__m256i *) lanes, sums);
            for (int lane = 0; lane < 8; ++lane) {
                dot += lanes[lane];
            }"""

NEON = r"""int32x4_t sums = vdupq_n_s32(0);
            for (int offset = 0; offset < QK8_0; offset += 16) {
                const int8x16_t a = vld1q_s8(left[block].qs + offset);
                const int8x16_t b = vld1q_s8(right[block].qs + offset);
                sums = vpadalq_s16(sums, vmull_s8(vget_low_s8(a), vget_low_s8(b)));
                sums = vpadalq_s16(sums, vmull_s8(vget_high_s8(a), vget_high_s8(b)));
            }
            dot = vaddvq_s32(sums);"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("arch", choices=("x86", "arm"))
    parser.add_argument("--apply", action="store_true", help="write to the specified checkout")
    args = parser.parse_args()
    rel = Path("ggml/src/ggml-cpu/arch") / args.arch / "quants.c"
    source = args.checkout / rel
    with source.open(encoding="utf-8", newline="") as file:
        original = file.read()
    if "edge-course Q8 experiment" in original:
        parser.error("the experimental code is already present in this checkout")
    signature = "void ggml_vec_dot_q8_0_q8_0("
    if original.count(signature) != 1:
        parser.error("unsupported checkout: could not find the one Q8_0 kernel definition")
    brace = original.index("{", original.index(signature))
    if args.arch == "x86":
        condition, body = "defined(__AVX2__)", AVX2
    else:
        condition, body = "defined(__aarch64__) && defined(__ARM_NEON)", NEON
    insertion = KERNEL.replace("ENABLE_EXPERIMENT", condition).replace("SIMD_BODY", body)
    if "\r\n" in original:
        insertion = insertion.replace("\n", "\r\n")
    modified = original[:brace + 1] + insertion + original[brace + 1:]
    values = (original.splitlines(keepends=True), modified.splitlines(keepends=True))
    diff = difflib.unified_diff(*values, fromfile=f"a/{rel.as_posix()}", tofile=f"b/{rel.as_posix()}")
    print("".join(diff), end="")
    if args.apply:
        with source.open("w", encoding="utf-8", newline="") as file:
            file.write(modified)


if __name__ == "__main__":
    main()
