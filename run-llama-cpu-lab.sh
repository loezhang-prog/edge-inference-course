#!/usr/bin/env bash
set -euo pipefail

for tool in git cmake c++ curl python3; do
    command -v "$tool" >/dev/null || { printf 'Missing tool: %s\n' "$tool" >&2; exit 1; }
done

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
upstream="$repo/third_party/llama.cpp"
if [[ ! -f "$upstream/include/llama.h" ]]; then
    printf 'Run git submodule update --init --recursive from %s\n' "$repo" >&2
    exit 1
fi
lab="$repo/.local/baseline"
mkdir -p "$lab/models" "$lab/results"
revision="$(git -C "$upstream" rev-parse HEAD)"
if [[ ! -e "$lab/llama.cpp/.git" ]]; then
    git -C "$upstream" worktree add --detach "$lab/llama.cpp" "$revision"
elif [[ "$(git -C "$lab/llama.cpp" rev-parse HEAD)" != "$revision" ]]; then
    printf 'Existing experiment uses a different llama.cpp revision: %s\n' "$lab/llama.cpp" >&2
    exit 1
fi
cd "$lab/llama.cpp"
threads=4
if (( $(nproc) < threads )); then threads=$(nproc); fi

echo '1/3 Build llama.cpp and run CPU inference'
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TOOLS=ON
cmake --build build --target llama-cli llama-bench --parallel "$threads"

download_model() {
    local quant="$1" file
    file="qwen2.5-1.5b-instruct-${quant}.gguf"
    if [[ ! -s "$lab/models/$file" ]]; then
        curl -fL --retry 3 -o "$lab/models/$file.partial" \
            "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51/$file"
        mv "$lab/models/$file.partial" "$lab/models/$file"
    fi
}

q4="$lab/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
q8="$lab/models/qwen2.5-1.5b-instruct-q8_0.gguf"
download_model q4_k_m
build/bin/llama-cli -m "$q4" -ngl 0 -t "$threads" -n 32 --single-turn \
    -p 'Explain CPU inference in one sentence.' </dev/null 2>&1 | tee "$lab/results/cli.log"

echo '2/3 Benchmark both quantizations with identical settings'
download_model q8_0
for model in "$q4" "$q8"; do
    name=$(basename "$model" .gguf)
    build/bin/llama-bench -m "$model" -ngl 0 -t "$threads" -p 256 -n 64 -r 5 \
        | tee "$lab/results/$name.md"
done

echo '3/3 Add first-token timing to llama-simple and validate it'
python3 - <<'PY'
from pathlib import Path

source = Path("examples/simple/simple.cpp")
code = source.read_text()
sample = "new_token_id = llama_sampler_sample(smpl, ctx, -1);"
start = "const auto t_main_start = ggml_time_us();"
if "first_token_ms=" not in code:
    if code.count(sample) != 1 or code.count(start) != 1:
        raise SystemExit("llama-simple source changed; inspect its generation loop before patching")
    code = code.replace(start, start + "\n    bool first_token = true;")
    code = code.replace(sample, sample + """
            if (first_token && !llama_vocab_is_eog(vocab, new_token_id)) {
                const double elapsed_ms = (ggml_time_us() - t_main_start) / 1000.0;
                fprintf(stderr, "first_token_ms=%.3f\\n", elapsed_ms);
                first_token = false;
            }""")
    source.write_text(code)
PY
git diff -- examples/simple/simple.cpp > "$lab/results/first-token.patch"
cmake --build build --target llama-simple --parallel "$threads"
build/bin/llama-simple -m "$q4" -ngl 0 -n 16 'CPU inference is' \
    2>&1 | tee "$lab/results/first-token.log"
grep -Eq 'first_token_ms=[0-9]+\.[0-9]+' "$lab/results/first-token.log"

{
    echo '# llama.cpp CPU 推理实验'
    echo
    printf '运行环境：%s\n\n' "$(uname -srmo)"
    lscpu | awk -F: '/^Model name:/ { print "CPU：" $2; exit }'
    printf '\n源码提交：`%s`\n\n' "$(git rev-parse HEAD)"
    echo '## 源码构建和运行'
    echo
    echo '```bash'
    echo 'cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TOOLS=ON'
    printf 'cmake --build build --target llama-cli llama-bench --parallel %s\n' "$threads"
    printf 'build/bin/llama-cli -m ../models/%s -ngl 0 -t %s -n 32 --single-turn -p "Explain CPU inference in one sentence."\n' "$(basename "$q4")" "$threads"
    echo '```'
    echo
    echo '## Q4_K_M 与 Q8_0'
    echo
    echo '测试模型为 Qwen2.5-1.5B-Instruct，GGUF 来自 Qwen 官方仓库提交 91cad51。'
    printf '均使用 CPU 和 %s 线程，重复 5 次。pp256 为 256 token 的提示词处理，tg64 为 64 token 的生成。\n\n' "$threads"
    printf '命令为 `build/bin/llama-bench -m MODEL -ngl 0 -t %s -p 256 -n 64 -r 5`。\n\n' "$threads"
    for model in "$q4" "$q8"; do
        printf '### %s\n\n文件大小：%s 字节\n\n' "$(basename "$model")" "$(stat -c %s "$model")"
        cat "$lab/results/$(basename "$model" .gguf).md"
        echo
    done
    echo '## 首 token 延迟'
    echo
    echo '改动位于 examples/simple/simple.cpp。计时从生成循环开始，到第一个非结束 token 采样完成，包含 prefill 和首次采样。模型加载、分词和终端输出在计时区间之外。'
    echo
    printf '重新构建命令为 `cmake --build build --target llama-simple --parallel %s`。\n\n' "$threads"
    echo '用 `build/bin/llama-simple -m ../models/qwen2.5-1.5b-instruct-q4_k_m.gguf -ngl 0 -n 16 "CPU inference is"` 验证。'
    echo
    printf '`%s`\n\n' "$(grep -oE 'first_token_ms=[0-9]+\.[0-9]+' "$lab/results/first-token.log")"
    echo '原始日志和 C++ 补丁在 results/。'
} > "$lab/README.md"
printf 'Report: %s\n' "$lab/README.md"
