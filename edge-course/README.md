# 端侧推理第 1～14 周代码课

对应 [16 周学习计划](../端侧推理社招学习计划.md)。每周先复现，再做一项小改动并保存结果。

| 周 | 代码 | 自己完成的验证 |
|---|---|---|
| 1 | [已有推理基线](../run-llama-cpu-lab.sh) | 看懂构建、量化对照和首 token 补丁。 |
| 2～3 | [C++ CLI](infer.cpp) | 理解 RAII 和推理链路。改变提示词长度，比较加载、prefill、首 token、decode。 |
| 4 | [测量脚本](measure.py) | 比较 Q4/Q8 的大小、延迟、吞吐和 Linux 峰值 RSS。 |
| 5～6 | [Android 构建、部署及采样](android.ps1) | 交叉编译 ARM64 并用 adb 部署，在真机对照两个采样负载。 |
| 7 | [独立 int8 点积](../i8-dot/CMakeLists.txt) | 比较 scalar 与 AVX2，增加一个边界长度用例。 |
| 8～10 | [Q8 AVX2/NEON 补丁](patch_q8.py)、[数值和速度测试](q8_kernel_check.cpp) | 理解真实量化块格式。以原始 ggml 为基线，比较算子误差、耗时和整模型结果。 |
| 11～12 | [测量脚本](measure.py)、[CMake](CMakeLists.txt) | 比较线程、上下文和资源消耗，保留可复现的 CSV、参数和提交。 |
| 13～14 | [Q8 算子测试](q8_kernel_check.cpp)、[Q8 补丁](patch_q8.py) | 选择引擎分支。验证开启与关闭 AVX2 的构建，为实际输入形状补数值及性能回归。 |

## 从第 2 周开始

在 Ubuntu 终端进入仓库根目录。先按 [项目首页](../README.md) 初始化子模块并运行基线脚本。测量脚本需要 Python 3.9 或更新版本，安装 GNU time 后可记录峰值 RSS。

~~~bash
course="$PWD/edge-course"
upstream="$PWD/third_party/llama.cpp"
lab="$PWD/.local/baseline"
build="$PWD/.local/edge-course-build"
q4="$lab/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
q8="$lab/models/qwen2.5-1.5b-instruct-q8_0.gguf"
cmake -S "$course" -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target edge-cli q8-kernel-check --parallel 4
"$build/edge-cli" "$q4" 4 1024 32 'Once upon a time,'
python3 "$course/measure.py" "$build/edge-cli" "$q4" "$q8" --threads 4 --prompt-repeats 1 20 --output "$build/baseline.csv"
~~~

first_token_ms 从 prefill 到首次采样。start_to_first_token_ms 还包含模型加载、分词和上下文初始化。CLI 在生成完成后一起输出文本，两个指标都记录内部采样时间。

## Android 部署

在 Windows PowerShell 进入仓库根目录，并把 ANDROID_NDK 环境变量设置成自己的 NDK 路径。只传前三个参数会交叉编译。传入 Model 与 Results 参数会通过 adb 部署，手机提供 simpleperf 时加 Profile 开关。

~~~powershell
& .\edge-course\android.ps1 -LlamaSource "$PWD\third_party\llama.cpp" -BuildDir "$PWD\.local\edge-course-android" -Ndk $env:ANDROID_NDK
~~~

## Q8 算子和整模型对照

接着使用前面在 Ubuntu 设置的变量。在独立检出上应用补丁。ARM64 交叉编译选 arm 参数。

~~~bash
candidate="$PWD/.local/llama-q8-experiment"
ab="$PWD/.local/edge-course-candidate-build"
git -C "$upstream" worktree add --detach "$candidate" HEAD
python3 "$course/patch_q8.py" "$candidate" x86
python3 "$course/patch_q8.py" "$candidate" x86 --apply > "$build/q8.diff"
cmake -S "$course" -B "$ab" -DLLAMA_SOURCE="$candidate" -DCMAKE_BUILD_TYPE=Release
cmake --build "$ab" --target edge-cli q8-kernel-check --parallel 4
ctest --test-dir "$build" --output-on-failure
ctest --test-dir "$ab" --output-on-failure
"$build/q8-kernel-check"
"$ab/q8-kernel-check"
python3 "$course/measure.py" "$build/edge-cli" "$q8" --candidate "$ab/edge-cli" --output "$build/q8-ab.csv"
~~~

确认 profiling 实际命中 Q8_0 × Q8_0。现有 ggml 已有 SIMD，实验方案的收益靠数据判断。第 11 周给测量脚本加入 --threads 1 2 4 --contexts 512 1024 2048，第 13 周另建目录加入 -DGGML_NATIVE=OFF -DGGML_AVX2=OFF 验证原有兼容路径，第 14 周给算子测试加入从模型热点找到的代表性长度。
